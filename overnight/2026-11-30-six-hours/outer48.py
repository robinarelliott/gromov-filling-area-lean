"""All-gap endpoint perturbations of an exactly lifted 48-pair certificate."""
from fourier_replay import reconstruct
import fourier_lift as f
from doubling import design,action,rows,matrix,integer_witness
from nested24 import precise
from fixed24 import D,P,put
from pathlib import Path
from fractions import Fraction
import argparse,ctypes,json,time
from math import pi
import numpy as np
import clarabel
from scipy import sparse
class Model:
    def __init__(self,opt):
        self.opt=opt;self.folder=D/opt.output;self.folder.mkdir(exist_ok=True)
        path=self.folder/'starting-proof.json'
        if not path.exists():put(path,json.loads((f.FOLDER/'verified.json').read_text()))
        proof=json.loads(path.read_text())
        even,_,act=reconstruct(proof)
        fac=np.asarray(proof['factors'],np.int64);psd=fac@fac.transpose(0,1,3,2)
        m=np.zeros((len(f.MODES),f.S+1,f.S+1),np.int64);m[:,:f.S,:f.S]=psd[:,0]-psd[:,1]
        den=f.L*1024**2
        num=np.einsum('kd,kab->dab',f.C[:,1::2],m)
        assert int(abs(num).max())*P+den<2**63
        odd=(P*num+den//2)//den
        whole=np.zeros((48,48,48),np.int64);whole[::2]=even;whole[1::2]=odd[:,f.G[:,None],f.G]
        self.base=whole
        assert act/Fraction(proof['budget'])==Fraction(proof['ratio'])
        self.floor=2*Fraction(proof['budget'])+Fraction(24**2,2*P)
        self.slot,self.coeff=design(48,opt.depth)
        self.i,self.j=np.triu_indices(48,1)
        self.pool=[]
        for k in range(opt.depth+1):
            p=D/'words'/f'n48-q1-r{k}.bin'
            if p.exists():self.pool.append(np.memmap(p,mode='r',dtype=np.uint8).reshape(-1,48))
            else:self.pool.append(np.asarray([a for a in rows(48,k) if min(a)==k],np.uint8))
        self.starts=np.cumsum([0]+list(map(len,self.pool)))
        lib=ctypes.CDLL(str(D/'phase48.dylib'));self.kernel=lib.scan48
        p=ctypes.c_void_p;self.kernel.argtypes=[p,p,ctypes.c_int,ctypes.c_int,p,p,ctypes.c_int]
    def extract(self,ids):
        ix=np.searchsorted(self.starts[1:],ids,side='right')
        res=np.empty((len(ids),48),np.uint8)
        for k in np.unique(ix):res[ix==k]=self.pool[k][ids[ix==k]-self.starts[k]]
        return res
    def scan(self,tab,ids,sweeps,grad):
        r=self.extract(ids);w=np.ascontiguousarray(tab/P,np.float32)
        v=np.empty(len(ids),np.float32);g=np.empty((len(ids),1128) if grad else 1,np.float32)
        self.kernel(w.ctypes.data,r.ctypes.data,len(r),sweeps,v.ctypes.data,g.ctypes.data,int(grad))
        return v,g
    def table(self,x):return self.base+np.r_[0,np.rint(P*x).astype(np.int64)][self.slot]
    def run(self):
        n=len(self.coeff);baseact=float(action(self.base));folder=self.folder;cap=float(self.floor)+.5
        rng=np.random.default_rng(14752);state=folder/'master.npz'
        if state.exists():
            z=np.load(state);a,rhs,x,center,step=(z[k] for k in ('a','rhs','x','center','step'));step=int(step);best=float(z['best'])
        else:a=np.empty((0,n));rhs=np.empty(0);center=np.zeros(n);x=center.copy();step=0;best=0.
        pinned=set(range(24));active=np.arange(60);zeros=np.zeros_like(self.base)
        print('48-pair endpoint search',len(x),np.diff(self.starts).tolist(),baseact*pi*pi/float(self.floor),flush=True)
        while time.time()<1796045240 and not (folder/'stop').exists():
            table=self.table(x);scope=[active]
            for h,p in enumerate(self.pool):
                size=len(p)
                if step%12==0:
                    length=min(size,90000);idx=((step//12)*length+np.arange(length))%size
                else:idx=rng.choice(size,min(size,2500),replace=False)
                scope.append(idx+self.starts[h])
            scope=np.unique(np.concatenate(scope));val,_=self.scan(table,scope,10,False)
            ids=scope[np.argsort(val)[-220:]]
            val,g=self.scan(table,ids,100,True);keep=np.argsort(val)[-60:];g=g[keep];r=self.extract(ids[keep])
            if (folder/'hard.npy').exists():pinned.update(map(int,np.load(folder/'hard.npy')))
            exact=np.array(sorted(pinned) if len(pinned)<75 else rng.choice(sorted(pinned),75,replace=False),int)
            er=self.extract(exact);tabf=(table/P,zeros)
            zz=[precise(tabf,w,.004) for w in er]
            high=max(val.max(),max(d.sum()/2 for d,_,_ in zz))
            r=np.vstack([r,er]);g=np.vstack([g,[e[1] for e in zz]])
            sl=self.slot[self.j-self.i,r[:,self.i],r[:,self.j]]
            feats=np.zeros((len(r),n+1));np.add.at(feats,(np.arange(len(r))[:,None],sl),g)
            raw=(self.base[self.j-self.i,r[:,self.i],r[:,self.j]]*g).sum(1)/P
            assert np.max(abs((raw+feats[:,1:]@x)[:len(keep)]-val[keep]))<.12
            a=np.vstack([a,feats[:,1:]]);rhs=np.r_[rhs,cap-raw-.45]
            active=np.unique(np.r_[ids,exact])
            score=(baseact+self.coeff@x)*pi*pi/max(float(self.floor),high)
            if step%12==0:
                print('scan',step,'estimate',score,'norm',high,flush=True)
                if score>best or step%48==0:
                    np.savez_compressed(folder/f'scan-{step:05}.npz',x=x,estimate=score,high=high)
                    if score>best:best=score;center=x.copy()
            if step%5==0:
                tmp=folder/'stage.npz';np.savez_compressed(tmp,a=a,rhs=rhs,x=x,center=center,step=step,best=best);tmp.replace(state)
            box=min(4000.,300+step*5);rho=max(.000006,.00022/(1+step/30))
            mat=sparse.vstack([sparse.hstack([sparse.csr_matrix(a),-np.ones((len(rhs),1))]),sparse.eye(n+1),-sparse.eye(n+1)],format='csc')
            settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_threads=1
            sol=clarabel.DefaultSolver(sparse.diags(np.r_[np.full(n,rho),1.e-7],format='csc'),np.r_[-self.coeff-rho*center,.66],
               mat,np.r_[rhs,np.full(n,box),1000.,np.full(n,box),0.],[clarabel.NonnegativeConeT(mat.shape[0])],settings).solve()
            if sol.x is None or not np.isfinite(sol.x).all():raise ValueError(sol.status)
            x=.65*x+.35*np.asarray(sol.x[:-1])
            if len(rhs)>2200:
                keep=np.argsort(rhs-a@x)[:1000];a=a[keep];rhs=rhs[keep]
            step+=1
def options():
    p=argparse.ArgumentParser();p.add_argument('--depth',type=int,default=2);p.add_argument('--output',default='outer48d2')
    p.add_argument('--verify',type=Path);return p.parse_args()
if __name__=='__main__':Model(options()).run()
