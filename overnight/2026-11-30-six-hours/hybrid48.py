"""Optimize direct outer 48-anchor matrices jointly with the interleaved interior."""
from outer48 import Model as Outer
import fourier_lift as f
from fixed24 import D,P,cases,action,put
from nested24 import precise
from doubling import design
from pathlib import Path
from fractions import Fraction
from math import pi
import numpy as np
import clarabel,ctypes,json,time,argparse
from scipy import sparse
class Model:
    def __init__(self,opt):
        self.opt=opt;self.folder=D/opt.output;self.folder.mkdir(exist_ok=True)
        self.inner=f.Model();self.oldn=len(self.inner.gain)
        # Reuse the native full 48-by-48 scan and the outer orbit enumeration.
        self.outer=Outer(argparse.Namespace(output=opt.output,depth=opt.depth))
        self.outer.slot,self.outer.coeff=design(48,opt.depth);self.i,self.j=self.outer.i,self.outer.j
        self.gain=np.r_[self.inner.gain,self.outer.coeff/2]
        p=cases()
        # The first 48,962 words have half-grid minimum 0,1,2. The transition
        # class after those has minimum 3. Every remaining word uses unit or
        # coarser coefficients and has half-grid minimum at least 4.
        assert opt.depth in (2,3)
        self.deep=p[48962:] if opt.depth==2 else p[48962+len(f.parent.inherited.transition_profiles(f.parent.extra_slots(48,3,4)[0])):]
        self.even=((self.j-self.i)%2)==0
        self.floor=9789.
    def tables(self,x):
        old=x[:self.oldn];w,k=self.inner.tables(old)
        cone=f.unpack(old[self.inner.n:].reshape(len(f.MODES),2,f.T))
        diff=(cone[:,0]-cone[:,1])[:,f.G[:,None],f.G]
        big=np.zeros((48,48,48))
        big[::2]=w
        big[1::2]=np.einsum('kd,kab->dab',f.C[:,1::2]/f.L,diff,optimize=True)
        big+=np.r_[0,x[self.oldn:]][self.outer.slot]
        return w,k,big
    def initial(self):
        p=self.folder/'starting-proof.json';doc=json.loads(p.read_text())
        fac=np.asarray(doc['factors'],np.int64);psd=(fac@fac.transpose(0,1,3,2))/1024**2
        small=np.r_[np.array(doc['delta'])/P,(psd[:,:,f.A,f.B]*f.sv).ravel()]
        x=np.r_[small,np.zeros(len(self.outer.coeff))]
        prior=D/f'outer48d{self.opt.depth}'/'verified.json'
        if prior.exists():
            old=json.loads(prior.read_text());x[self.oldn:]=np.asarray(old['delta'])/P
        return x
    def cuts48(self,rows,g):
        even=self.even;i=self.i[even];j=self.j[even];m=len(rows);ii=np.arange(m)[:,None]
        sl=self.inner.slot[(j-i)//2,rows[:,i],rows[:,j]]
        coeff=np.zeros((m,self.inner.n+1));np.add.at(coeff,(ii,sl),g[:,even])
        raw=(self.inner.frozen[(j-i)//2,rows[:,i],rows[:,j]]*g[:,even]).sum(1)/P
        i,j=self.i[~even],self.j[~even];sl=f.index[f.G[rows[:,i]],f.G[rows[:,j]]]
        spec=np.zeros((m,len(f.MODES),2,f.T))
        det=g[:,~even]
        for k in range(len(f.MODES)):
            temp=np.zeros((m,f.T+1));np.add.at(temp,(ii,sl),det*(f.C[k,j-i]/f.L))
            spec[:,k,0]=temp[:,:f.T]/f.sv;spec[:,k,1]=-spec[:,k,0]
        end=np.zeros((m,len(self.outer.coeff)+1));sl=self.outer.slot[self.j-self.i,rows[:,self.i],rows[:,self.j]]
        np.add.at(end,(ii,sl),g)
        return .5*np.c_[coeff[:,1:],spec.reshape(m,-1),end[:,1:]],raw/2
    def run(self):
        n=len(self.gain);rng=np.random.default_rng(44357);folder=self.folder
        state=folder/'master.npz';cap=max(9791.,self.floor+1.5);baseact=float(action(self.inner.frozen));ni=self.inner.n
        if state.exists():
            z=np.load(state);a,rhs,x,center,step=(z[k] for k in ('a','rhs','x','center','step'));step=int(step);best=float(z['best'])
        else:
            x=self.initial();center=x.copy();step=0;a=np.zeros((0,n));rhs=np.empty(0);best=0.
        pinned=[set(range(28)),set()];active=[np.arange(60),np.arange(60)]
        nz=n-self.oldn
        print('joint family',n,'outer',self.outer.starts[-1],'inner',len(self.deep),flush=True)
        while time.time()<1796045240 and not (folder/'stop').exists():
            w,k,big=self.tables(x);full=step%12==0;high=0.
            for t in (0,1):
                if t==0:
                    parts=[active[t]]
                    for h,pool in enumerate(self.outer.pool):
                        size=len(pool)
                        if full:
                            le=min(size,75000)
                            if getattr(self,'deep_search',False) and size>le:
                                part=np.r_[rng.integers(size,size=le//2),((step//12)*le//2+np.arange(le//2))%size]
                            else:part=((step//12)*le+np.arange(le))%size
                        else:part=rng.choice(size,min(2100,size),replace=False)
                        parts.append(self.outer.starts[h]+part)
                    ids=np.unique(np.concatenate(parts))
                    bigi=np.rint(big*P).astype(np.int64)
                    vs=self.outer.scan(bigi,ids,10,False)[0]/2
                    hot=ids[np.argsort(vs)[-180:]]
                    vs,det=self.outer.scan(bigi,hot,90,True);vs/=2
                    keep=np.argsort(vs)[-55:];rows=self.outer.extract(hot[keep]);det=det[keep]
                else:
                    ids=(self.select_deep(step,rng,active[t]) if hasattr(self,"select_deep") else
                         np.arange(len(self.deep)) if full else np.unique(np.r_[active[t],rng.choice(len(self.deep),6500,replace=False)]))
                    vals=self.inner.scan(w,k,self.deep[ids],10)[0]
                    hot=ids[np.argsort(vals)[-240:]]
                    vs,det,re=self.inner.scan(w,k,self.deep[hot],85,True)
                    keep=np.argsort(vs)[-60:];rows=self.deep[hot[keep]];det=det[keep];re=re[keep]
                if getattr(self,'deep_search',False) and t==0:
                    stress=folder/'stress-latest.npy'
                    always=np.load(stress)[-35:] if stress.exists() else np.empty(0,int)
                else:always=np.empty(0,int)
                hard=folder/f'hard{t}.npy'
                if hard.exists():pinned[t].update(map(int,np.load(hard)))
                exact=np.array(sorted(pinned[t]) if len(pinned[t])<70 else rng.choice(sorted(pinned[t]),70,replace=False),int)
                exact=np.unique(np.r_[exact,always]).astype(int)
                if not exact.size:exact=hot[np.argsort(vs)[-5:]]
                er=self.outer.extract(exact) if t==0 else self.deep[exact]
                tab=(big,np.zeros_like(big)) if t==0 else (w,k)
                zz=[precise(tab,row,.003) for row in er]
                high=max(high,float(vs.max()),max(e[0].sum()/(4 if t==0 else 2) for e in zz))
                rows=np.vstack([rows,er]);det=np.vstack([det,[e[1] for e in zz]])
                if t==0:feats,raw=self.cuts48(rows,det)
                else:
                    re=np.vstack([re,[e[2] for e in zz]])
                    feats,raw=self.inner.cuts(rows,det,re);feats=np.c_[feats,np.zeros((len(rows),nz))]
                assert np.max(abs((raw+feats@x)[:len(keep)]-vs[keep]))<.14
                a=np.vstack([a,feats]);rhs=np.r_[rhs,cap-raw-.4]
                active[t]=np.unique(np.r_[hot,exact])
            score=(baseact+self.gain@x)*pi*pi/max(self.floor,high)
            if full:
                print('scan',step,'estimate',score,'norm',high,flush=True)
                if score>best or step%60==0:
                    np.savez_compressed(folder/f'scan-{step:05}.npz',x=x,estimate=score,high=high)
                    if score>best:best=score;center=x.copy()
            if step%5==0:
                tmp=folder/'stage.npz';np.savez_compressed(tmp,a=a,rhs=rhs,x=x,center=center,step=step,best=best);tmp.replace(state)
            boxes=np.r_[np.full(ni,min(1700.,400+step*3)),np.full(self.oldn-ni,min(1000.,180+step)),np.full(nz,min(2500.,400+step*3))]
            if getattr(self,'deep_search',False):
                radius=getattr(self,"trust_radius",45.)+min(getattr(self,"trust_growth",65.),step/10)
                boxes=np.maximum(boxes,np.abs(center)+radius)
                upper=np.minimum(boxes,center+radius)
                lower=np.minimum(boxes,-center+radius)
            else:upper=lower=boxes
            mat=sparse.vstack([sparse.hstack([sparse.csr_matrix(a),-np.ones((len(rhs),1))]),
               sparse.eye(n+1),-sparse.eye(n+1),-sparse.eye(n+1,format='csr')[ni:self.oldn]],format='csc')
            cones=[clarabel.NonnegativeConeT(len(rhs)+2*(n+1))]+[clarabel.PSDTriangleConeT(f.S) for _ in range(2*len(f.MODES))]
            rho=max(.000012,.00035/(1+step/40))
            settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_threads=1;settings.max_iter=70
            sol=clarabel.DefaultSolver(sparse.diags(np.r_[np.full(n,rho),1e-7],format='csc'),
                np.r_[-self.gain-rho*center,.66],mat,np.r_[rhs,upper,2000.,lower,0.,np.zeros(self.oldn-ni)],cones,settings).solve()
            if sol.x is None or not np.isfinite(sol.x).all() or 'Infeasible' in str(sol.status):raise ValueError(sol.status)
            x=.72*x+.28*np.asarray(sol.x[:-1])
            if len(rhs)>2100:
                keep=np.argsort(rhs-a@x)[:950];a=a[keep];rhs=rhs[keep]
            step+=1
def options():
    p=argparse.ArgumentParser();p.add_argument('--depth',type=int,default=2);p.add_argument('--output',default='hybrid48d2')
    p.add_argument('--verify',type=Path);return p.parse_args()
if __name__=='__main__':Model(options()).run()
