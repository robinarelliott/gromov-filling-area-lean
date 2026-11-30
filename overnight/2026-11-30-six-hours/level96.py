"""A 96-pair calibration using local direct checks and a 48-pair interior."""
from fixed24 import D,P,put,action
from doubling import design
from fourier_lift import bareiss_positive
from nested24 import precise
import strong48
from VerifyTwentyFourPairTwoGrid import boundary_cells
from fractions import Fraction
from pathlib import Path
import numpy as np
from math import pi
import clarabel,ctypes,time,json,argparse
from scipy import sparse
L=65536;H=1024;S=3;MODES=np.arange(1,48,2)
Q=np.rint(L*np.cos(np.outer(MODES,np.arange(48)*pi/48))).astype(np.int64);Q[:,0]+=96
C=np.rint(L*np.sin(np.outer(MODES,np.arange(96)*pi/96))).astype(np.int64)
GA=np.minimum(S,np.minimum(np.arange(48),47-np.arange(48)))
A,B=np.tril_indices(S);A,B=B,A;sv=np.where(A==B,1.,np.sqrt(2));T=len(A)
ix=np.full((S+1,S+1),T,int);ix[A,B]=ix[B,A]=np.arange(T)
def unpack(v):
    u=np.zeros(v.shape[:-1]+(S+1,S+1));u[...,A,B]=u[...,B,A]=v/sv
    return u
def verify_modes():
    lg=np.arange(48)[None,:]-np.arange(48)[:,None];odd=2*lg+1
    for q,c in zip(Q,C):
        kk=q[abs(lg)];cc=np.sign(odd)*c[abs(odd)]
        assert bareiss_positive(np.block([[kk,cc],[cc.T,kk]]))
def new_action():
    pay=np.zeros((len(MODES),T+1),np.int64)
    pair=ix[GA[:,None],GA]
    for d in range(1,96,2):
        mass=(96-d)*boundary_cells(96,d).reshape(48,2,48,2).sum((1,3))
        for k in range(len(MODES)):np.add.at(pay[k],pair,C[k,d]*mass)
    return pay[:,:T]/(4.*96**2*L*sv)
def parent_form(folder):
    dest=folder/'parent48.json';data=D/'correct48d3'
    if not dest.exists():
        while True:
            paths=[data/'verified.json',data/'exhaustive'/'verified.json']
            proofs=[json.loads(p.read_text()) for p in paths if p.exists()]
            if proofs:
                doc=max(proofs,key=lambda z:z['area'])
                if doc['area']>=6.107 or time.time()>1796029600:
                    put(dest,doc);break
            time.sleep(15)
    doc=json.loads(dest.read_text())
    m=strong48.Strong(argparse.Namespace(depth=3,output='correct48d3'))
    _,_,w=strong48.make(m,doc)
    assert action(w)/(2*Fraction(doc['budget']))==Fraction(doc['ratio'])
    return w,2*Fraction(doc['budget'])
class Model:
    def __init__(self,o):
        self.opt=o;self.folder=D/o.output;self.folder.mkdir(exist_ok=True)
        self.parent,self.budget=parent_form(self.folder)
        self.sl48,c48=design(48,2);self.sl96,c96=design(96,2);self.w48=len(c48);self.w96=len(c96)
        a=new_action();self.c=np.r_[c48,np.stack([a,-a],axis=1).ravel(),c96/2]
        self.end=len(self.c)-self.w96
        self.ij=[np.triu_indices(96,1),np.triu_indices(48,1)]
        self.pools=[[np.memmap(D/'words'/f'n96-q1-r{h}.bin',mode='r',dtype=np.uint8).reshape(-1,96) for h in (0,1,2)],
                    []]
        from doubling import rows
        self.pools[1]=[np.asarray([r for r in rows(48,1) if min(r)==1],np.uint8),
                        np.memmap(D/'words'/'n48-q1-r2.bin',mode='r',dtype=np.uint8).reshape(-1,48)]
        self.starts=[np.cumsum([0]+list(map(len,z))) for z in self.pools]
        p=ctypes.c_void_p
        self.k0=ctypes.CDLL(str(D/'phase96.dylib')).scan96
        self.k0.argtypes=[p,p,ctypes.c_int,ctypes.c_int,p,p,ctypes.c_int]
        self.k1=ctypes.CDLL(str(D/'mixed48.dylib')).mixed48
        self.k1.argtypes=[p,p,p,ctypes.c_int,ctypes.c_int,p,p,p,ctypes.c_int]
    def extract(self,t,ids):
        sh=np.searchsorted(self.starts[t][1:],ids,side='right')
        out=np.empty((len(ids),96 if t==0 else 48),np.uint8)
        for s in np.unique(sh):out[sh==s]=self.pools[t][s][ids[sh==s]-self.starts[t][s]]
        return out
    def tables(self,x):
        w=self.parent/P+np.r_[0,x[:self.w48]][self.sl48]
        cone=unpack(x[self.w48:self.end].reshape(len(MODES),2,T))
        plus=(cone[:,0]+cone[:,1])[:,GA[:,None],GA];minus=(cone[:,0]-cone[:,1])[:,GA[:,None],GA]
        real=np.einsum('kd,kab->dab',Q/L,plus,optimize=True)
        odd=np.einsum('kd,kab->dab',C[:,1::2]/L,minus,optimize=True)
        big=np.zeros((96,96,96));big[::2]=w.repeat(2,1).repeat(2,2)
        big[1::2]=odd.repeat(2,1).repeat(2,2);big+=np.r_[0,x[self.end:]][self.sl96]
        return big,w,real
    def scan(self,t,tables,rows,sweeps,grad):
        big,w,k=tables;r=np.ascontiguousarray(rows,np.uint8);val=np.empty(len(rows),np.float32)
        shape=(len(rows),len(self.ij[t][0])) if grad else 1
        det=np.empty(shape,np.float32);re=np.zeros(shape,np.float32) if t==0 else np.empty(shape,np.float32)
        if t==0:
            tab=np.ascontiguousarray(big,np.float32);self.k0(tab.ctypes.data,r.ctypes.data,len(r),sweeps,val.ctypes.data,det.ctypes.data,int(grad));val/=2
        else:
            tab=np.ascontiguousarray(w,np.float32);real=np.ascontiguousarray(k,np.float32)
            self.k1(tab.ctypes.data,real.ctypes.data,r.ctypes.data,len(r),sweeps,val.ctypes.data,det.ctypes.data,re.ctypes.data,int(grad))
        return val,det,re
    def cuts(self,t,r,det,re):
        i,j=self.ij[t];m=len(r);idx=np.arange(m)[:,None]
        if t==0:
            ev=(j-i)%2==0;g=(j[ev]-i[ev])//2;a=r[:,i[ev]]//2;b=r[:,j[ev]]//2
            olddet=det[:,ev]
        else:g=j-i;a=r[:,i];b=r[:,j];olddet=det
        c=np.zeros((m,self.w48+1));np.add.at(c,(idx,self.sl48[g,a,b]),olddet)
        raw=(self.parent[g,a,b]*olddet).sum(1)/P
        cs=np.zeros((m,len(MODES),2,T))
        if t==0:
            e=~ev;a=r[:,i[e]]//2;b=r[:,j[e]]//2;lag=j[e]-i[e];sl=ix[GA[a],GA[b]]
        else:lag=j-i;sl=ix[GA[a],GA[b]];ds=ix[GA[r],GA[r]]
        for h in range(len(MODES)):
            f=np.zeros((m,T+1))
            if t==0:np.add.at(f,(idx,sl),det[:,e]*(C[h,lag]/L))
            else:
                np.add.at(f,(idx,sl),re*(Q[h,lag]/L));np.add.at(f,(idx,ds),Q[h,0]/(2.*L))
            cs[:,h,0]=f[:,:T]/sv;cs[:,h,1]=(1 if t else -1)*cs[:,h,0]
        tail=np.zeros((m,self.w96+1))
        if t==0:np.add.at(tail,(idx,self.sl96[j-i,r[:,i],r[:,j]]),det)
        fac=.5 if t==0 else 1.
        return fac*np.c_[c[:,1:],cs.reshape(m,-1),tail[:,1:]],fac*raw
    def run(self):
        n=len(self.c);folder=self.folder;rng=np.random.default_rng(77320);state=folder/'master.npz';baseact=float(getattr(self,"base_action",action(self.parent)))
        if state.exists():
            z=np.load(state);a,rhs,x,center,step=(z[k] for k in ('a','rhs','x','center','step'));step=int(step);best=float(z['best'])
        else:x=self.initial() if hasattr(self,"initial") else np.zeros(n);center=x.copy();a=np.empty((0,n));rhs=np.empty(0);step=0;best=0.
        active=[np.arange(48),np.arange(24)];pinned=[set(range(48)),set(range(12))]
        print('96-pair family',n,'parent',baseact*pi*pi/float(self.budget),'coverage',[int(v[-1]) for v in self.starts],flush=True)
        cap=float(self.budget)+3.
        while time.time()<1796045240 and not (folder/'stop').exists():
            tabs=self.tables(x);full=step%12==0;high=0
            for t,pools in enumerate(self.pools):
                parts=[active[t]]
                for h,pool in enumerate(pools):
                    size=len(pool);le=min(36000 if full else 1300,size)
                    if full:ids=np.r_[rng.integers(size,size=le//2),((step//12)*le//2+np.arange(le-le//2))%size]
                    else:ids=rng.integers(size,size=le)
                    parts.append(self.starts[t][h]+ids)
                ids=np.unique(np.concatenate(parts));r=self.extract(t,ids)
                v=self.scan(t,tabs,r,8,False)[0];hot=ids[np.argsort(v)[-140:]];r=self.extract(t,hot)
                v,dt,re=self.scan(t,tabs,r,70,True);kk=np.argsort(v)[-40:]
                rr=r[kk];dt=dt[kk];re=re[kk];high=max(high,float(v.max()))
                hard=folder/f'hard{t}.npy'
                if hard.exists():pinned[t].update(map(int,np.load(hard)))
                exact=np.array(sorted(pinned[t]) if len(pinned[t])<40 else rng.choice(sorted(pinned[t]),40,replace=False),int)
                recent=folder/f"stress-latest{t}.npy"
                if recent.exists():exact=np.unique(np.r_[exact,np.load(recent)[-25:]])
                er=self.extract(t,exact);tf=(tabs[0],np.zeros_like(tabs[0])) if t==0 else tabs[1:]
                zz=[precise(tf,row,.004) for row in er]
                high=max(high,max(e[0].sum()/(4 if t==0 else 2) for e in zz))
                rr=np.vstack([rr,er]);dt=np.vstack([dt,[e[1] for e in zz]]);re=np.vstack([re,[e[2] for e in zz]])
                f,orig=self.cuts(t,rr,dt,re)
                assert np.max(abs((orig+f@x)[:len(kk)]-v[kk]))<.2
                a=np.vstack([a,f]);rhs=np.r_[rhs,cap-orig-.45];active[t]=np.unique(np.r_[hot,exact])
            score=(baseact+self.c@x)*pi*pi/max(float(self.budget),high)
            if full:
                print('scan',step,'estimate',score,'norm',high,flush=True)
                if score>best or step%48==0:
                    np.savez_compressed(folder/f'scan-{step:05}.npz',x=x,high=high,estimate=score)
                    if score>best:best=score;center=x.copy()
            if step%5==0:
                tmp=folder/'stage.npz';np.savez_compressed(tmp,a=a,rhs=rhs,x=x,center=center,step=step,best=best);tmp.replace(state)
            radius=(getattr(self,"initial_radius",65)+min(step/5,getattr(self,"max_radius_increment",120)));rho=max(.000009,.0002/(1+step/30))
            mat=sparse.vstack([sparse.hstack([sparse.csr_matrix(a),-np.ones((len(rhs),1))]),sparse.eye(n+1),-sparse.eye(n+1),
                               -sparse.eye(n+1,format='csr')[self.w48:self.end]],format='csc')
            boxes=np.full(n,radius)
            cones=[clarabel.NonnegativeConeT(len(rhs)+2*(n+1))]+[clarabel.PSDTriangleConeT(S) for _ in range(2*len(MODES))]
            settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_threads=1;settings.max_iter=70
            sol=clarabel.DefaultSolver(sparse.diags(np.r_[np.full(n,rho),1e-7],format='csc'),np.r_[-self.c-rho*center,.67],mat,
                np.r_[rhs,center+boxes,3000.,boxes-center,0.,np.zeros(self.end-self.w48)],cones,settings).solve()
            if sol.x is None or not np.isfinite(sol.x).all() or 'Infeasible' in str(sol.status):raise ValueError(sol.status)
            x=.72*x+.28*np.asarray(sol.x[:-1])
            if len(rhs)>1750:
                keep=np.argsort(rhs-a@x)[:830];a=a[keep];rhs=rhs[keep]
            step+=1
def options():
    p=argparse.ArgumentParser();p.add_argument('--output',default='level96');p.add_argument('--verify',type=Path)
    return p.parse_args()
if __name__=='__main__':Model(options()).run()
