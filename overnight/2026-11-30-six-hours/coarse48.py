"""All interior scores use full 24-by-24 matrices on a certified nonuniform grid."""
import argparse,json,time
from fractions import Fraction
from math import pi
import numpy as np
from scipy import sparse
import clarabel
import fourier_lift as f
import fourier_replay as fr
import strong48 as st
import strong_audit as au
import stress48 as stress
from fixed24 import D,P,put,action,parent
from doubling import design
from hybrid48 import Model as Hybrid
from hybrid_replay import ROUND_CHARGE
from nested24 import precise
class Model(Hybrid):
    def __init__(self,o):
        self.opt=o;self.folder=D/o.output;self.folder.mkdir(exist_ok=True)
        # Reconstruct the fixed even part of the warm start using its native basis.
        pp=self.folder/'seed.json'
        if not pp.exists():put(pp,json.loads((D/'hybrid48d2'/'verified.json').read_text()))
        self.seed=json.loads(pp.read_text());fixed=fr.reconstruct(self.seed)[0]
        source=st.Strong(argparse.Namespace(output='correct48d3',depth=3));self.outer=source.outer
        self.deep_ranges=[source.deep]
        for j in range(2,6):
            p=D/'words'/f'coarse24-root{j}.bin'
            self.deep_ranges.append(4*np.memmap(p,mode='r',dtype=np.uint8).reshape(-1,24))
        self.deep=np.ascontiguousarray(np.vstack(self.deep_ranges),np.uint8)
        self.ranges=np.cumsum([0]+list(map(len,self.deep_ranges)))
        self.deep_ranges=None
        self.i,self.j=self.outer.i,self.outer.j;self.even=(self.j-self.i)%2==0
        f.G=np.searchsorted([0,1,3,5,7,11,15,19,23],np.minimum(np.arange(48),47-np.arange(48)))
        f.S=9;f.A,f.B=np.tril_indices(f.S);f.A,f.B=f.B,f.A
        f.T=len(f.A);f.sv=np.where(f.A==f.B,1.,np.sqrt(2))
        f.index=np.full((f.S+1,f.S+1),f.T,int);f.index[f.A,f.B]=f.index[f.B,f.A]=np.arange(f.T)
        f.SURFACE=f.angular_action()
        self.inner=f.Model();self.inner.frozen=fixed;self.inner.slot=np.zeros_like(self.inner.slot)
        ids={};co=[0]
        for d in range(1,24):
            mass=f.boundary_cells(48,2*d)
            for a in range(48):
                for b in range(48):
                    dep=min(a,b,47-a,47-b)
                    if dep<4:continue
                    div=2 if dep<8 else 4
                    key=(div,*parent.grid.orbit(48//div,d,a//div,b//div))
                    if key not in ids:ids[key]=len(co);co.append(0)
                    ix=ids[key];self.inner.slot[d,a,b]=ix;co[ix]+=(24-d)*int(mass[a,b])
        live=np.flatnonzero(co);rn=np.zeros(len(co),np.int32);rn[live]=np.arange(1,len(live)+1)
        self.inner.slot=rn[self.inner.slot];self.inner.n=len(live)
        self.inner.coeff=np.asarray(co)[live]/(2.*48**2)
        angular=f.SURFACE/(4.*48**2*f.L*f.sv)
        self.inner.gain=np.r_[self.inner.coeff,np.stack([angular,-angular],axis=1).ravel()]
        self.oldn=len(self.inner.gain);self.gain=np.r_[self.inner.gain,self.outer.coeff/2]
        self.parent_budget=Fraction(1);self.floor=float(Fraction(self.seed['budget']))
        self.baseact=float(action(fixed))
    def initial(self):
        fac=np.asarray(self.seed['factors'],np.int64);ps=fac@fac.transpose(0,1,3,2)
        full=np.zeros((len(f.MODES),2,f.S,f.S));full[:,:,:6,:6]=ps/1024**2
        sl,_=design(48,2);tab=np.r_[0,np.asarray(self.seed['outer'])/P][sl]
        oe=np.zeros(len(self.outer.coeff)+1);oe[self.outer.slot.ravel()]=tab.ravel()
        return np.r_[np.zeros(self.inner.n),(full[:,:,f.A,f.B]*f.sv).ravel(),oe[1:]]
    def exact(self,doc):
        de=np.asarray(doc['delta'],np.int64);oe=np.asarray(doc['outer'],np.int64);fa=np.asarray(doc['factors'],np.int64)
        assert de.shape==(self.inner.n,) and oe.shape==(len(self.outer.coeff),)
        assert fa.shape==(len(f.MODES),2,f.S,f.S) and int(abs(fa).max())<2**19
        assert max(int(abs(v).max()) for v in (de,oe))<2**23
        gram=fa@fa.transpose(0,1,3,2);total=gram.sum(1);diff=gram[:,0]-gram[:,1]
        den=f.L*1024**2
        assert len(f.MODES)*max(int(abs(f.Q).max()),int(abs(f.C).max()))*max(int(abs(total).max()),int(abs(diff).max()))*P+den<2**63
        kg=(P*np.einsum('kd,kab->dab',f.Q,total)+den//2)//den
        og=(P*np.einsum('kd,kab->dab',f.C[:,1::2],diff)+den//2)//den
        for a in range(f.S):kg[0,a,a]+=12
        w=self.inner.frozen+np.r_[0,de][self.inner.slot];k=np.ascontiguousarray(kg[:,f.G[:,None],f.G])
        b=np.zeros((48,48,48),np.int64);b[::2]=w;b[1::2]=og[:,f.G[:,None],f.G];b+=np.r_[0,oe][self.outer.slot]
        assert max(int(abs(v).max()) for v in (w,k,b))<2**25
        for arr in (w,k):
            for dep,div in ((4,2),(8,4)):
                sub=arr[:,dep:48-dep,dep:48-dep]
                assert np.array_equal(sub[:,::div,::div].repeat(div,1).repeat(div,2),sub)
        return w,k,b
    def run(self):
        folder=self.folder;state=folder/'master.npz';rng=np.random.default_rng(56338);nv=len(self.gain)
        if state.exists():
            z=np.load(state);a,rhs,x,center,step=(z[h] for h in ('a','rhs','x','center','step'));best=float(z['best']);step=int(step);radius=float(z['radius'])
        else:
            x=self.initial();center=x.copy();a=np.zeros((0,nv));rhs=np.empty(0);step=0;best=0.;radius=2.0
        cap=self.floor+.5;active=[np.arange(64),np.arange(64)]
        print('coverage',self.outer.starts[-1],np.diff(self.ranges).tolist(),'variables',nv,flush=True)
        while time.time()<1796045240 and not (folder/'stop').exists():
            w,k,big=self.tables(x);full=step%8==0;high=0.
            for t in (0,1):
                ranges=self.ranges if t else self.outer.starts
                parts=[active[t]]
                for h,size in enumerate(np.diff(ranges)):
                    le=min(size,26000 if full else 2400)
                    parts.append(ranges[h]+rng.integers(size,size=le))
                ids=np.unique(np.concatenate(parts))
                if t:
                    vals=self.inner.scan(w,k,self.deep[ids],10)[0];hot=ids[np.argsort(vals)[-180:]]
                    v,dt,re=self.inner.scan(w,k,self.deep[hot],85,True);tab=(w,k);extract=lambda ix:self.deep[ix]
                else:
                    bi=np.rint(P*big).astype(np.int64)
                    vals=self.outer.scan(bi,ids,10,False)[0];hot=ids[np.argsort(vals)[-180:]]
                    v,dt=self.outer.scan(bi,hot,85,True);v/=2;tab=(big,np.zeros_like(big));extract=self.outer.extract
                keep=np.argsort(v)[-45:];hard=[]
                for p in ([folder/'hard0.npy',folder/'stress-latest.npy',D/'correct48d3'/'stress-latest.npy',folder/'exhaustive'/'difficult.npy'] if t==0 else [folder/'hard1.npy']):
                    if p.exists():hard.extend(np.load(p)[-100:])
                idx=np.unique(np.r_[hot[keep[-10:]],rng.choice(hard,min(28,len(hard)),replace=False),np.arange(10)]).astype(int)
                er=extract(idx);zz=[precise(tab,r,.003) for r in er];ratio=.5 if t else .25
                high=max(high,float(v.max()),max(z[0].sum()*ratio for z in zz))
                rr=np.vstack([extract(hot[keep]),er]);dt=np.vstack([dt[keep],[z[1] for z in zz]])
                if t:
                    re=np.vstack([re[keep],[z[2] for z in zz]]);feat,raw=self.inner.cuts(rr,dt,re)
                    feat=np.c_[feat,np.zeros((len(rr),len(self.outer.coeff)))]
                else:feat,raw=self.cuts48(rr,dt)
                err=np.max(abs((raw+feat@x)[:len(keep)]-v[keep]));assert err<.16,(t,err)
                a=np.vstack([a,feat]);rhs=np.r_[rhs,cap-raw-.25]
                active[t]=np.unique(np.r_[hot,idx])
            score=(self.baseact+self.gain@x)*pi*pi/high
            if full:
                print('scan',step,'estimate',score,'norm',high,'radius',radius,flush=True)
                if score>best or step%40==0:
                    np.savez_compressed(folder/f'scan-{step:05}.npz',x=x,estimate=score,high=high)
                if score>best+2e-5 or step==0:
                    best=score;center=x.copy();radius=min(24.,radius*1.17)
                elif score<best-.002:
                    radius=max(.7,radius*.64);x=center.copy()
                else:radius=min(24.,radius*1.06)
            if step%5==0:
                tmp=folder/'stage.npz';np.savez_compressed(tmp,a=a,rhs=rhs,x=x,center=center,step=step,best=best,radius=radius);tmp.replace(state)
            if len(rhs)>2300:
                # Preserve the most violated constraints at BOTH the trial and bundle center.
                idx=np.union1d(np.argsort(rhs-a@x)[:650],np.argsort(rhs-a@center)[:650]);a=a[idx];rhs=rhs[idx]
            pen=max(.00004,.001/(1+step/70))
            mat=sparse.vstack([sparse.hstack([sparse.csr_matrix(a),-np.ones((len(rhs),1))]),sparse.eye(nv+1),-sparse.eye(nv+1),-sparse.eye(nv+1,format='csr')[self.inner.n:self.oldn]],format='csc')
            cones=[clarabel.NonnegativeConeT(len(rhs)+2*(nv+1))]+[clarabel.PSDTriangleConeT(f.S) for _ in range(2*len(f.MODES))]
            opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_threads=1;opt.max_iter=75
            # Factor scale and freely fitted endpoint weights differ substantially.
            radii=np.r_[np.full(self.inner.n,3*radius),np.full(self.oldn-self.inner.n,radius),np.full(len(self.outer.coeff),4*radius)]
            sol=clarabel.DefaultSolver(sparse.diags(np.r_[np.full(nv,pen),1e-7],format='csc'),np.r_[-self.gain-pen*center,.65],
                 mat,np.r_[rhs,center+radii,2500.,radii-center,0.,np.zeros(self.oldn-self.inner.n)],cones,opt).solve()
            assert sol.x is not None and np.isfinite(sol.x).all() and 'Infeasible' not in str(sol.status),sol.status
            x=.6*x+.4*np.asarray(sol.x[:-1]);step+=1

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='coarse48');ap.add_argument('--stress',action='store_true');ap.add_argument('--audit',action='store_true')
    ap.add_argument('--verify',type=__import__('pathlib').Path);ap.add_argument('--workers',type=int,default=3)
    o=ap.parse_args();o.depth=3;m=Model(o)
    if o.stress:
        stress.make=lambda m,d:m.exact(d);stress.go(o,m);return
    if not o.audit and not o.verify:m.run();return
    au.make=lambda m,d:m.exact(d);f.verify_modes()
    folder=m.folder/'exhaustive';folder.mkdir(exist_ok=True);dest=folder/'verified.json'
    if o.verify:
        doc=json.loads(o.verify.read_text());r=au.audit(m,doc,0,folder,o.verify.name,None,o.workers,True)
        assert str(r[0])==doc['ratio'];print('Exact replay passed',r[0],float(r[0])*pi*pi,flush=True);return
    tried=set();done=folder/'tested.json'
    if done.exists():tried.update(json.loads(done.read_text()))
    while time.time()<1796045240 and not (folder/'stop').exists():
        result=au.choose(m,folder,tried)
        if not result:time.sleep(20);continue
        score,path,h,doc=result
        prior=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else Fraction(m.seed['ratio'])
        if score<max(6.106,float(prior)*pi*pi+.0009):time.sleep(20);continue
        with np.load(path) as z:h=max(h,float(z['high']))
        print('Testing global coarse interior',path.name,score,flush=True)
        result=au.audit(m,doc,h,folder,path.name,prior,o.workers)
        tried.add(path.name);put(done,sorted(tried))
        if result:
            ratio,b=result
            if ratio>prior:
                doc.update(ratio=str(ratio),budget=str(b),area=float(ratio)*pi*pi,source=path.name,profiles=[int(m.outer.starts[-1]),len(m.deep)])
                put(folder/('proof-'+path.stem+'.json'),doc);put(dest,doc);print('Global interior exact certificate',doc['area'],flush=True)
if __name__=='__main__':main()
