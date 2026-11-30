"""A dense angular calibration proved using complete 24-anchor profile tests."""
from fixed24 import D,P,put,action,cases,parent,weights
import fourier_replay as fr
import fourier_lift as f
import nested_replay as nr
from nested24 import precise
import numpy as np
import argparse,ctypes,json,time
from pathlib import Path
from math import pi,lcm
from fractions import Fraction
from scipy import sparse
import clarabel

def cells(n,d):
    x=np.arange(n,dtype=np.int16)
    delta=abs(x[:,None]-x);q=x[:,None]+x+1
    margin=np.minimum(np.minimum(d-delta,q-d),2*n-d-q)
    return (margin>=0).astype(np.int8)+(margin>0).astype(np.int8)

def kernel(n,mode):
    # A Gaussian-integer Gram matrix. Its positivity is independent of
    # how accurately the integers approximate samples of a character.
    scale=256;ng=2*n;j=np.arange(ng)
    c=np.rint(scale*np.cos(pi*np.arange(n)/n)).astype(np.int64)
    s=np.rint(scale*np.sin(pi*np.arange(n)/n)).astype(np.int64)
    c=np.r_[c,-c][mode*j%ng];s=np.r_[s,-s][mode*j%ng]
    q=np.empty(n,np.int64);v=q.copy()
    for gap in range(n):
        cc=np.roll(c,-gap);ss=np.roll(s,-gap)
        q[gap]=c@cc+s@ss;v[gap]=c@ss-s@cc
    assert np.array_equal(q[1:][::-1],(-1)**mode*q[1:])
    assert np.array_equal(v[1:][::-1],-(-1)**mode*v[1:])
    return q,v,ng*scale**2

def slots():
    dep=np.minimum(np.arange(48),47-np.arange(48));arr=np.zeros((24,48,48),np.int32);keys={};coef=[0]
    for d in range(1,24):
        mass=f.boundary_cells(48,2*d)
        for a in range(48):
            for b in range(48):
                small=min(dep[a],dep[b]);div=1 if small<4 else 2 if small<8 else 4
                key=(div,*parent.grid.orbit(48//div,d,a//div,b//div))
                if key not in keys:keys[key]=len(coef);coef.append(0)
                idx=keys[key];arr[d,a,b]=idx;coef[idx]+=(24-d)*int(mass[a,b])
    live=np.flatnonzero(coef);rn=np.zeros(len(coef),np.int32);rn[live]=np.arange(1,len(live)+1)
    return rn[arr],np.asarray(coef)[live]/(2.*48**2)

class Model:
    def __init__(self,o):
        self.opt=o;self.folder=D/o.output;self.folder.mkdir(exist_ok=True);self.N=o.anchors
        assert self.N%48==0 and self.N<=2048
        self.m=self.N//24
        src=self.folder/'seed.json'
        if not src.exists():put(src,json.loads((D/'hybrid48d2'/'verified.json').read_text()))
        self.seed=json.loads(src.read_text());self.base=fr.reconstruct(self.seed)[0]
        self.pool=self.pools()
        self.sl,self.co=slots();self.na=len(self.co);self.ij=np.triu_indices(24,1)
        self.modes=np.arange(1,25);self.G=np.searchsorted([0,1,3,5,7,11,23],np.minimum(np.arange(48),47-np.arange(48)))
        self.S=7;self.A,self.B=np.tril_indices(self.S);self.A,self.B=self.B,self.A
        self.T=len(self.A);self.sv=np.where(self.A==self.B,1.,np.sqrt(2))
        self.ix=np.empty((self.S,self.S),int);self.ix[self.A,self.B]=self.ix[self.B,self.A]=np.arange(self.T)
        self.pair=self.ix[self.G[:,None],self.G];ss=np.where(np.arange(48)<24,1,-1)
        self.signs=np.stack([np.ones((48,48),int) if h%2 else ss[:,None]*ss for h in self.modes])
        q,s,den=zip(*(kernel(self.N,int(h)) for h in self.modes));assert len(set(den))==1
        self.Q=np.array(q)[:,::self.m];self.sn=np.array(s);self.denom=den[0]
        self.an,self.ad=self.pay()
        gain=np.asarray(self.an/self.ad,float)/self.sv
        self.c=np.r_[self.co,np.stack([gain,-gain],axis=1).ravel()]
        self.scan24=f.Model().scan
    def pools(self):
        p=cases();fine=[parent.grid.representatives(2,r) for r in (0,1,2)]
        fine.append(np.memmap(D/'words'/'n24-q2-r3.bin',mode='r',dtype=np.uint8).reshape(-1,24))
        fine.append(p[-(519989+573310):-519989])
        fine.extend(4*np.memmap(D/'words'/f'coarse24-root{r}.bin',mode='r',dtype=np.uint8).reshape(-1,24) for r in range(2,6))
        self.starts=np.cumsum([0]+list(map(len,fine)))
        return np.ascontiguousarray(np.vstack(fine),np.uint8)
    def pay(self):
        n=self.N;m=self.m;t=n//48
        pay=np.zeros((2,n,self.T),np.int64);p24=np.zeros((2,24,self.T),np.int64)
        pair=self.pair.ravel();osi=self.signs[1].ravel()
        for d in range(1,n):
            mass=cells(n,d).reshape(48,t,48,t).sum((1,3)).ravel()
            for j,mult in enumerate((1,osi)):np.add.at(pay[j,d],pair,(n-d)*mass*mult)
            if d%m==0:
                h=d//m;mass=f.boundary_cells(48,2*h).ravel()
                assert np.array_equal(cells(48,2*h),mass.reshape(48,48))
                for j,mult in enumerate((1,osi)):np.add.at(p24[j,h],pair,(24-h)*mass*mult)
        d0=2*n*n*m*m*self.denom;d1=4*48**2*self.denom;den=lcm(d0,d1)
        nums=[]
        for j,mode in enumerate(self.modes):
            t=0 if mode%2 else 1
            sn=self.sn[j].astype(object)
            nums.append((sn@pay[t])*(den//d0)-(sn[::m]@p24[t])*(den//d1))
        return np.asarray(nums,dtype=object),den
    def unpack(self,v):
        a=np.zeros(v.shape[:-1]+(self.S,self.S));a[...,self.A,self.B]=a[...,self.B,self.A]=v/self.sv
        return a
    def initial(self):
        x=np.zeros(len(self.c));fac=np.asarray(self.seed['factors'],np.int64)
        ps=(fac@fac.transpose(0,1,3,2))/1024**2
        full=np.zeros((24,2,self.S,self.S));full[::2,:,:6,:6]=2*ps
        x[self.na:]=(full[:,:,self.A,self.B]*self.sv).ravel()
        return x
    def tables(self,x):
        g=self.unpack(x[self.na:].reshape(24,2,self.T)).sum(1)
        amps=g[:,self.G[:,None],self.G]*self.signs
        k=np.einsum('kd,kab->dab',self.Q/(2.*self.denom),amps,optimize=True)
        return self.base/P+np.r_[0,x[:self.na]][self.sl],np.ascontiguousarray(k)
    def export(self,x):
        v=self.unpack(x[self.na:].reshape(24,2,self.T));s,b=np.linalg.eigh(v)
        fa=np.rint(1024*b*np.sqrt(np.maximum(s,0))[...,None,:]).astype(np.int64)
        return dict(anchors=self.N,delta=np.rint(P*x[:self.na]).astype(int).tolist(),factors=fa.tolist())
    def exact(self,doc):
        assert doc['anchors']==self.N
        fa=np.asarray(doc['factors'],np.int64);delta=np.asarray(doc['delta'],np.int64)
        assert fa.shape==(24,2,self.S,self.S) and int(abs(fa).max())<2**19
        assert delta.shape==(self.na,) and int(abs(delta).max())<2**24
        gram=fa@fa.transpose(0,1,3,2);dif=gram[:,0]-gram[:,1];tot=gram.sum(1);h2=1024**2
        bump=Fraction(sum(int(a)*int(b) for a,b in zip(self.an.ravel(),dif[:,self.A,self.B].ravel())),self.ad*h2)
        w=self.base+np.r_[0,delta][self.sl];k=np.zeros_like(w)
        # Exact integer arithmetic for the Fourier sum. Split the two signs
        # before expansion into physical labels to minimize the work.
        pos=(self.Q[::2].T.astype(object)@tot[::2].reshape(12,-1)).reshape(24,self.S,self.S)
        alt=(self.Q[1::2].T.astype(object)@tot[1::2].reshape(12,-1)).reshape(24,self.S,self.S)
        raw=(pos[:,self.G[:,None],self.G]+alt[:,self.G[:,None],self.G]*self.signs[1])*P
        den=2*self.denom*h2
        k[:]=np.sign(raw)*((abs(raw)+den//2)//den)
        for a in range(48):k[0,a,a]+=12
        for t in (k,w):
            for dep,div in ((4,2),(8,4)):
                rr=t[:,dep:48-dep,dep:48-dep]
                if t is k:rr=rr[1:]
                assert np.array_equal(rr,rr[:,::div,::div].repeat(div,1).repeat(div,2))
        assert max(int(abs(t).max()) for t in (w,k))<2**25
        return (w,k),action(w)+bump
    def cuts(self,r,im,re):
        i,j=self.ij;idx=np.arange(len(r))[:,None];lag=j-i
        ft=np.zeros((len(r),self.na+1));np.add.at(ft,(idx,self.sl[lag,r[:,i],r[:,j]]),im)
        raw=(self.base[lag,r[:,i],r[:,j]]*im).sum(1)/P
        slot=self.pair[r[:,i],r[:,j]];diag=self.pair[r,r];ori=self.signs[1][r[:,i],r[:,j]]
        co=np.zeros((len(r),24,2,self.T))
        for h,mode in enumerate(self.modes):
            v=np.zeros((len(r),self.T))
            np.add.at(v,(idx,slot),re*(self.Q[h,lag]/(2.*self.denom))*(1 if mode%2 else ori))
            np.add.at(v,(idx,diag),self.Q[h,0]/(4.*self.denom))
            co[:,h,0]=co[:,h,1]=v/self.sv
        return np.c_[ft[:,1:],co.reshape(len(r),-1)],raw
    def run(self):
        folder=self.folder;state=folder/'master.npz';rng=np.random.default_rng(332481);nv=len(self.c)
        if state.exists():
            z=np.load(state);a,rhs,x,center,step=(z[h] for h in ('a','rhs','x','center','step'));best=float(z['best']);step=int(step);radius=float(z['radius'])
        else:
            x=self.initial();center=x.copy();step=0;best=0.;radius=2.;a=np.empty((0,nv));rhs=np.empty(0)
        cap=getattr(self,"target_cap",9792.);active=np.arange(75);baseact=float(action(self.base))
        print('dense anchors',self.N,'full 24-profile coverage',np.diff(self.starts).tolist(),'variables',nv,flush=True)
        while time.time()<1796045240 and not (folder/'stop').exists():
            tab=self.tables(x);full=step%10==0;parts=[active]
            for j,size in enumerate(np.diff(self.starts)):
                le=min(size,24000 if full else 1600);parts.append(self.starts[j]+rng.integers(size,size=le))
            ids=np.unique(np.concatenate(parts));vals=self.scan24(*tab,self.pool[ids],12)[0];hot=ids[np.argsort(vals)[-260:]]
            v,im,re=self.scan24(*tab,self.pool[hot],95,True);keep=np.argsort(v)[-70:]
            hard=folder/'hard.npy';perm=np.load(hard) if hard.exists() else np.arange(15)
            exact=np.unique(np.r_[hot[keep[-16:]],rng.choice(perm,min(50,len(perm)),replace=False),np.arange(12)])
            zz=[precise(tab,row,.002) for row in self.pool[exact]]
            high=max(float(v.max()),max(z[0].sum()/2 for z in zz));active=np.unique(np.r_[hot,exact])
            rows=self.pool[np.r_[hot[keep],exact]];im=np.vstack([im[keep],[z[1] for z in zz]]);re=np.vstack([re[keep],[z[2] for z in zz]])
            feat,orig=self.cuts(rows,im,re);assert np.max(abs((feat@x+orig)[:len(keep)]-v[keep]))<.12
            a=np.vstack([a,feat]);rhs=np.r_[rhs,cap-orig-.2]
            score=(baseact+self.c@x)*pi*pi/high
            if full:
                print('scan',step,'estimate',score,'cap',high,'radius',radius,flush=True)
                if score>best or step%40==0:np.savez_compressed(folder/f'scan-{step:05}.npz',x=x,high=high,estimate=score)
                if score>best+2e-5 or step==0:best=score;center=x.copy();radius=min(30.,radius*1.13)
                elif score<best-.003:radius=max(.3,radius*.7);x=center.copy()
                else:radius=min(30.,radius*1.07)
            if step%5==0:
                tmp=folder/'stage.npz';np.savez_compressed(tmp,x=x,a=a,rhs=rhs,center=center,step=step,best=best,radius=radius);tmp.replace(state)
            if len(rhs)>2200:
                ii=np.union1d(np.argsort(rhs-a@x)[:700],np.argsort(rhs-a@center)[:700]);a=a[ii];rhs=rhs[ii]
            mat=sparse.vstack([sparse.hstack([sparse.csr_matrix(a),-np.ones((len(rhs),1))]),sparse.eye(nv+1),-sparse.eye(nv+1),-sparse.eye(nv+1,format='csr')[self.na:nv]],format='csc')
            cones=[clarabel.NonnegativeConeT(len(rhs)+2*(nv+1))]+[clarabel.PSDTriangleConeT(self.S) for _ in range(48)]
            opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_threads=1;opt.max_iter=75
            radii=np.r_[np.full(self.na,4*radius),np.full(nv-self.na,radius)];rho=max(.00003,.0007/(1+step/70))
            sol=clarabel.DefaultSolver(sparse.diags(np.r_[np.full(nv,rho),1e-7],format='csc'),
                np.r_[-self.c-rho*center,.65],mat,np.r_[rhs,center+radii,4000.,radii-center,0.,np.zeros(nv-self.na)],cones,opt).solve()
            assert sol.x is not None and 'Infeasible' not in str(sol.status) and np.isfinite(sol.x).all(),sol.status
            x=.6*x+.4*np.asarray(sol.x[:-1]);step+=1
    def validate(self,doc,cap,strict,prior=None):
        (w,k),act=self.exact(doc)
        ids=fr.raw_check(w,k,self.pool,cap)
        if len(ids) and not strict:
            path=self.folder/'hard.npy';prev=np.load(path) if path.exists() else np.empty(0,int)
            tmp=self.folder/'hard-stage.npy';np.save(tmp,np.union1d(prev,ids[:450]));tmp.replace(path)
        tab=(w/P,k/P)
        for j in ids:
            row=self.pool[j];d=precise(tab,row,.001)[0]
            if fr.integer_gram(w,k,row,d,cap):continue
            if strict:raise ValueError(('failed',j))
            cap=max(cap,Fraction(int(np.ceil(16*(d.sum()/2+.15))),16))
            while not fr.integer_gram(w,k,row,d,cap):cap+=1
            if prior is not None and act/cap<=prior:return
        return act/cap,cap
    def audit(self):
        folder=self.folder;dest=folder/'verified.json';tried=set()
        if self.opt.verify:
            doc=json.loads(self.opt.verify.read_text());ratio,_=self.validate(doc,Fraction(doc['budget']),True)
            assert str(ratio)==doc['ratio'];print('Exact dense replay',ratio,float(ratio)*pi*pi,flush=True);return
        while time.time()<1796045240 and not (folder/'stop').exists():
            cand=[]
            for p in folder.glob('scan-*.npz'):
                if p.name in tried:continue
                try:
                    with np.load(p) as z:cand.append((float(z['estimate']),p))
                except (OSError,ValueError):pass
            if not cand:time.sleep(20);continue
            score,p=max(cand);prior=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else Fraction('591822619/962297856')
            if score<float(prior)*pi*pi+.0008:time.sleep(20);continue
            with np.load(p) as z:doc=self.export(z['x']);cap=Fraction(int(np.ceil(8*(float(z['high'])+.3))),8)
            print('Testing dense family',p.name,score,flush=True);tried.add(p.name)
            res=self.validate(doc,cap,False,prior)
            if res:
                ratio,b=res
                if ratio>prior:
                    doc.update(ratio=str(ratio),area=float(ratio)*pi*pi,budget=str(b),source=p.name,profiles=len(self.pool))
                    put(folder/('proof-'+p.stem+'.json'),doc);put(dest,doc);print('Exact dense certificate',doc['area'],flush=True)
def options():
    p=argparse.ArgumentParser();p.add_argument('--anchors',type=int,default=384);p.add_argument('--output',default='dense384')
    p.add_argument('--audit',action='store_true');p.add_argument('--verify',type=Path);return p.parse_args()
if __name__=='__main__':
    o=options();m=Model(o);m.audit() if o.audit or o.verify else m.run()
