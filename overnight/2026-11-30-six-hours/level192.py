"""A 192-pair lift with exact circulant Gram kernels and direct endpoint certificates."""
import argparse,ctypes,json,time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from math import pi
from pathlib import Path
import numpy as np
import clarabel
from scipy import sparse
from fixed24 import D,P,action,put
from dense_circle import cells,kernel
from nested24 import precise
from structure_check import physical,mixed
from VerifyTwentyFourPair6017 import orbit
from replay96 import gram
CHARGE=Fraction(96**2,4*P)
def slots(n,depth,low):
    sl=np.zeros((n,n,n),np.int32);keys={};co=[0];u=np.minimum(np.arange(n),n-1-np.arange(n));dep=np.minimum(u[:,None],u)
    use=(dep>=low)&(dep<=depth)
    for d in range(1,n):
        mass=cells(n,d)
        for a,b in zip(*np.nonzero(use&(mass>0))):
            key=orbit(n,d,a,b)
            if key not in keys:keys[key]=len(co);co.append(0)
            s=keys[key];sl[d,a,b]=s;co[s]+=(n-d)*int(mass[a,b])
    return sl,np.asarray(co[1:])/(2.*n*n)
def get_parent(folder):
    meta=folder/'parent.json'
    if not meta.exists():
        while True:
            choices=[]
            for run in ('correct96','rebased96','radial96','signed96','interior96','physical96'):
                for sub in ('exact',''):
                    src=D/run/sub/'verified.json'
                    if src.exists():
                        d=json.loads(src.read_text());choices.append((d['area'],run,d))
            if choices and (max(choices,key=lambda e:e[0])[0]>=6.116 or time.time()>1796035800):
                _,run,d=max(choices,key=lambda e:e[0]);put(meta,dict(run=run,proof=d));break
            time.sleep(15)
    info=json.loads(meta.read_text());run=info['run'];doc=info['proof']
    if run in ('interior96','physical96','extended96','dualdepth96'):
        import importlib,replay96 as rp
        module=importlib.import_module(run);m=module.Model(argparse.Namespace(output=run))
        w=(module.exact(m,doc) if run=='physical96' else rp.reconstruct(m,doc))[0];b=2*Fraction(doc['budget']);assert action(w)/b==Fraction(doc['ratio']);return w,b
    if run=='signed96':
        import signed96 as signed
        m=signed.Model(argparse.Namespace(output=run));w=signed.exact(m,doc)[0]
        b=2*Fraction(doc['budget']);assert action(w)/b==Fraction(doc['ratio']);return w,b
    if run=='radial96':
        from radial96 import Radial
        m=Radial(argparse.Namespace(output=run))
    else:
        import level96
        m=level96.Model(argparse.Namespace(output=run))
    import replay96
    w=replay96.reconstruct(m,doc)[0];b=2*Fraction(doc['budget']);assert action(w)/b==Fraction(doc['ratio'])
    return w,b
class Model:
    def __init__(self,o):
        self.o=o;self.folder=D/o.output;self.folder.mkdir(exist_ok=True);self.parent,self.floor=get_parent(self.folder)
        self.sl0,c0=slots(96,1,1);self.sl1,c1=slots(192,1,0);self.n0=len(c0)
        self.modes=np.arange(1,97);q,s,den=zip(*(kernel(192,int(h)) for h in self.modes))
        self.Q=np.asarray(q)[:,::2];self.C=np.asarray(s);self.den=den[0];self.end=self.n0+2*len(self.modes)
        self.aa=np.array([1,94]);self.g=np.zeros(96,int);self.g[self.aa]=1;sg=np.where(np.arange(96)<48,1,-1);self.s=sg
        gain=np.zeros(len(self.modes))
        for d in range(1,192,2):
            mass=cells(192,d).reshape(96,2,96,2).sum((1,3))[self.aa[:,None],self.aa]
            same=mass[0,0]+mass[1,1];opp=mass[0,1]+mass[1,0]
            gain+=(192-d)*(self.C[:,d]/self.den)*(same+np.where(self.modes%2,opp,-opp))/(4.*192**2)
        self.c=np.r_[c0,np.stack([gain,-gain],axis=1).ravel(),c1/2]
        self.pools=[[np.memmap(D/'words'/f'n192-q1-r{r}.bin',dtype=np.uint8,mode='r').reshape(-1,192) for r in (0,1)],
                    [np.memmap(D/'words'/'n96-q1-r1.bin',dtype=np.uint8,mode='r').reshape(-1,96)]]
        self.starts=[np.cumsum([0]+list(map(len,pp))) for pp in self.pools];self.ij=[np.triu_indices(n,1) for n in (192,96)]
        p=ctypes.c_void_p;self.k0=ctypes.CDLL(str(D/'phase192.dylib')).scan192;self.k1=ctypes.CDLL(str(D/'mixed96.dylib')).mixed96
        self.k0.argtypes=[p,p,ctypes.c_int,ctypes.c_int,p,p,ctypes.c_int];self.k1.argtypes=[p,p,p,ctypes.c_int,ctypes.c_int,p,p,p,ctypes.c_int]
    def extract(self,t,ix):
        hs=np.searchsorted(self.starts[t][1:],ix,side='right');r=np.empty((len(ix),192 if t==0 else 96),np.uint8)
        for h in np.unique(hs):sel=hs==h;r[sel]=self.pools[t][h][ix[sel]-self.starts[t][h]]
        return r
    def spread(self,same,opp):
        a=np.zeros((len(same),96,96),dtype=same.dtype);i,j=self.aa
        a[:,i,i]=a[:,j,j]=same;a[:,i,j]=a[:,j,i]=opp;return a
    def tables(self,x,integer=False):
        if integer:
            de=np.array(x['delta'],np.int64);oe=np.array(x['outer'],np.int64);u=np.array(x['amplitudes'],np.int64)
            assert de.shape==(self.n0,) and oe.shape==(len(self.c)-self.end,) and u.shape==(len(self.modes),2)
            assert np.all(u>=0) and max(int(abs(v).max()) for v in (de,oe,u))<2**24
            w=self.parent+np.r_[0,de][self.sl0];tt=u.sum(1);df=u[:,0]-u[:,1]
            assert len(self.modes)*max(int(abs(self.Q).max()),int(abs(self.C).max()))*int(tt.max())<2**61
            def scale(v):return np.sign(v)*((abs(v)+self.den//2)//self.den)
        else:
            w=self.parent/P+np.r_[0,x[:self.n0]][self.sl0];oe=x[self.end:];u=x[self.n0:self.end].reshape(-1,2);tt=u.sum(1);df=u[:,0]-u[:,1]
            def scale(v):return v/self.den
        sign=np.where(self.modes%2,1,-1);odd=self.spread(scale(df@self.C[:,1::2]),scale((df*sign)@self.C[:,1::2]))
        k=self.spread(scale(tt@self.Q),scale((tt*sign)@self.Q));b=np.zeros((192,192,192),dtype=w.dtype)
        b[::2]=w.repeat(2,1).repeat(2,2);b[1::2]=odd.repeat(2,1).repeat(2,2);b+=np.r_[0,oe][self.sl1]
        if integer:
            k[0,self.aa,self.aa]+=48
            difference=(w-self.parent)[:,2:94,2:94]
            if hasattr(self,'enumerated_inner_support'):
                assert not difference[~self.enumerated_inner_support[:,2:94,2:94]].any()
            else:assert not difference.any()
            assert not k[:,2:94,2:94].any()
            assert max(abs(b).max(),abs(k).max())<2**25
            physical(b);physical(w);mixed(k)
        return b,w,k
    def scan(self,t,tabs,r,sw,grad):
        rr=np.ascontiguousarray(r,np.uint8);v=np.empty(len(rr),np.float32);shape=(len(rr),len(self.ij[t][0])) if grad else 1
        im=np.empty(shape,np.float32);re=np.zeros(shape,np.float32)
        if t:
            w=np.ascontiguousarray(tabs[1],np.float32);k=np.ascontiguousarray(tabs[2],np.float32)
            self.k1(w.ctypes.data,k.ctypes.data,rr.ctypes.data,len(r),sw,v.ctypes.data,im.ctypes.data,re.ctypes.data,int(grad))
        else:
            b=np.ascontiguousarray(tabs[0],np.float32);self.k0(b.ctypes.data,rr.ctypes.data,len(r),sw,v.ctypes.data,im.ctypes.data,int(grad));v/=2
        return v,im,re
    def cuts(self,t,r,im,re):
        i,j=self.ij[t];idx=np.arange(len(r))[:,None];d=j-i
        if not t:
            ev=d%2==0;lag=d[ev]//2;a=r[:,i[ev]]//2;b=r[:,j[ev]]//2;g=im[:,ev]
        else:lag=d;a=r[:,i];b=r[:,j];g=im
        co=np.zeros((len(r),self.n0+1));np.add.at(co,(idx,self.sl0[lag,a,b]),g)
        raw=(self.parent[lag,a,b]*g).sum(1)/P;end=np.zeros((len(r),len(self.c)-self.end+1))
        if t:
            weight=self.Q[:,d]/self.den;mult=re
        else:
            lag=d[~ev];a=r[:,i[~ev]]//2;b=r[:,j[~ev]]//2;weight=self.C[:,lag]/self.den;mult=im[:,~ev]
            np.add.at(end,(idx,self.sl1[d,r[:,i],r[:,j]]),im)
        mask=self.g[a]*self.g[b];orientation=self.s[a]*self.s[b]
        ff=(mult*mask)@weight.T;ff[:,1::2]=((mult*mask*orientation)@weight[1::2].T)
        if t:ff+=.5*self.g[r].sum(1)[:,None]*(self.Q[:,0]/self.den)
        spec=np.stack([ff,ff if t else -ff],axis=2)
        scale=1 if t else .5
        return scale*np.c_[co[:,1:],spec.reshape(len(r),-1),end[:,1:]],scale*raw
    def export(self,x):
        return dict(delta=np.rint(P*x[:self.n0]).astype(int).tolist(),outer=np.rint(P*x[self.end:]).astype(int).tolist(),
                    amplitudes=np.rint(P*np.maximum(0,x[self.n0:self.end])).reshape(-1,2).astype(int).tolist())
    def train(self):
        n=len(self.c);folder=self.folder;rng=np.random.default_rng(113971);cap=float(self.floor)+2;state=folder/'master.npz';baseact=float(action(self.parent))
        if state.exists():
            z=np.load(state);a,rhs,x,center,step=(z[h] for h in ('a','rhs','x','center','step'));best=float(z['best']);step=int(step)
        else:x=np.zeros(n);center=x.copy();a=np.empty((0,n));rhs=np.empty(0);step=0;best=0.
        active=[np.arange(90),np.arange(40)]
        print('192 full coverage',[s[-1] for s in self.starts],'initial bound',baseact*pi*pi/float(self.floor),flush=True)
        while time.time()<1796045240 and not (folder/'stop').exists():
            tabs=self.tables(x);full=step%10==0;high=float(self.floor)
            for t in (0,1):
                parts=[active[t]]
                for h,size in enumerate(np.diff(self.starts[t])):parts.append(self.starts[t][h]+rng.integers(size,size=min(size,5500 if full else 900)))
                hf=folder/f'hard{t}.npy'
                if hf.exists():parts.append(np.load(hf)[-130:])
                ids=np.unique(np.concatenate(parts));r=self.extract(t,ids);v=self.scan(t,tabs,r,8,False)[0]
                keep=np.argsort(v)[-78:];hot=ids[keep];r=r[keep];v,im,re=self.scan(t,tabs,r,60,True);sel=np.argsort(v)[-31:]
                ex=hot[sel[-4:]];ex=np.unique(np.r_[ex,np.arange(4),np.load(hf)[-5:] if hf.exists() else np.empty(0,int)])
                er=self.extract(t,ex);tt=(tabs[0],np.zeros_like(tabs[0])) if not t else tabs[1:];zz=[precise(tt,row,.004) for row in er]
                high=max(high,float(v.max()),max(z[0].sum()/(2 if t else 4) for z in zz))
                rr=np.vstack([r[sel],er]);im=np.vstack([im[sel],[z[1] for z in zz]]);re=np.vstack([re[sel],[z[2] for z in zz]])
                phi,raw=self.cuts(t,rr,im,re);assert np.max(abs((phi@x+raw)[:len(sel)]-v[sel]))<.55
                a=np.vstack([a,phi]);rhs=np.r_[rhs,cap-raw-.65];active[t]=np.unique(np.r_[hot,ex])
            score=(baseact+self.c@x)*pi*pi/high
            if full:
                print('scan',step,'estimate',score,'cap',high,flush=True)
                if score>best or step%30==0:np.savez_compressed(folder/f'scan-{step:05}.npz',x=x,high=high,estimate=score)
                if score>best:best=score;center=x.copy()
            if step%5==0:
                p=folder/'pending.npz';np.savez_compressed(p,x=x,a=a,rhs=rhs,center=center,step=step,best=best);p.replace(state)
            if len(rhs)>1700:
                kk=np.union1d(np.argsort(rhs-a@x)[:600],np.argsort(rhs-a@center)[:550]);a=a[kk];rhs=rhs[kk]
            rad=18+min(65,step/5);lower=center-rad;lower[self.n0:self.end]=np.maximum(0,lower[self.n0:self.end])
            mat=sparse.vstack([sparse.hstack([sparse.csr_matrix(a),-np.ones((len(rhs),1))]),sparse.eye(n+1),-sparse.eye(n+1)],format='csc')
            rho=max(.00002,.00035/(1+step/50));opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_threads=1;opt.max_iter=80
            sol=clarabel.DefaultSolver(sparse.diags(np.r_[np.full(n,rho),1e-7],format='csc'),np.r_[-self.c-rho*center,.64],mat,np.r_[rhs,center+rad,5000.,-lower,0.],
                        [clarabel.NonnegativeConeT(mat.shape[0])],opt).solve()
            assert sol.x is not None and np.isfinite(sol.x).all() and 'Infeasible' not in str(sol.status)
            x=.65*x+.35*np.asarray(sol.x[:-1]);step+=1
    def validate(self,doc,cap,strict,prior):
        b,w,k=self.tables(doc,True);act=action(b)/2
        if strict:assert cap>=self.floor+CHARGE
        else:cap=max(self.floor+CHARGE,cap)
        for t in (1,0):
            wt=(w,k) if t else (b,np.zeros_like(b));tf=tuple(v/P for v in wt);names=(('fastmixed96','verifymixed96'),('verifymixed96','verifymixed96')) if t else ((('fastgram192' if strict else 'sparseneighbor192'),'verify192'),('verify192','verify192'))
            fns=[];p=ctypes.c_void_p
            for file,name in names:
                fn=getattr(ctypes.CDLL(str(D/(file+'.dylib'))),name);fn.argtypes=[p]*(3 if t else 2)+[ctypes.c_int,ctypes.c_int,ctypes.c_int64,p];fns.append(fn)
            addr=[w.ctypes.data,k.ctypes.data] if t else [b.ctypes.data]
            def trace(cp):return int(2*P*(cp-CHARGE) if t else 4*P*cp)
            def test(r,cp):
                left=np.arange(len(r))
                for fn,sw in ((fns[0],3),(fns[0],14),(fns[1],70)):
                    if not len(left):break
                    rr=np.ascontiguousarray(r[left]);fl=np.empty(len(rr),np.uint8);fn(*addr,rr.ctypes.data,len(rr),sw,trace(cp),fl.ctypes.data);left=left[fl==0]
                return left
            hp=self.folder/f'hard{t}.npy';hard=set(np.load(hp)) if hp.exists() else set()
            with ThreadPoolExecutor(max_workers=self.o.workers) as ex:
                for h,pool in enumerate(self.pools[t]):
                    for off in range(0,len(pool),self.o.workers*2500):
                        jobs=[]
                        for j in range(off,min(len(pool),off+self.o.workers*2500),2500):
                            rr=np.ascontiguousarray(pool[j:j+2500]);jobs.append((j,rr,ex.submit(test,rr,cap)))
                        for j,rr,job in jobs:
                            left=job.result()
                            if len(left) and not strict:
                                hard.update(self.starts[t][h]+j+left[:75]);tmp=self.folder/f'hard-tmp{t}.npy';np.save(tmp,np.array(sorted(hard),int));tmp.replace(hp)
                            for ix in left:
                                r=rr[ix];dg=precise(tf,r,.001)[0]
                                if gram(wt,r,dg,trace(cap)):continue
                                if strict:raise ValueError(('failed',t,h,j+ix))
                                cap=max(cap,Fraction(int(np.ceil(16*(dg.sum()/(2 if t else 4)+.22))),16)+(CHARGE if t else 0))
                                while not gram(wt,r,dg,trace(cap)):cap+=1
                                if act/cap<=prior:return
                    print('192 check',t,h,len(pool),float(act/cap)*pi*pi,flush=True)
        return act/cap,cap
    def audit(self):
        f=self.folder;dest=f/'verified.json';tried=set()
        if self.o.verify:
            doc=json.loads(self.o.verify.read_text());r=self.validate(doc,Fraction(doc['budget']),True,None)
            assert str(r[0])==doc['ratio'];print('Strict complete 192 replay',r[0],float(r[0])*pi*pi,flush=True);return
        while time.time()<1796045240 and not (f/'stop').exists():
            ss=[]
            for p in f.glob('scan-*.npz'):
                if p.name in tried:continue
                try:
                    with np.load(p) as z:ss.append((float(z['estimate']),p,float(z['high'])))
                except (OSError,ValueError):pass
            if not ss:time.sleep(20);continue
            score,p,h=max(ss);prior=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else action(self.parent)/self.floor
            if score<float(prior)*pi*pi+.0009:time.sleep(20);continue
            with np.load(p) as z:doc=self.export(z['x'])
            tried.add(p.name);print('Testing 192',p.name,score,flush=True)
            rr=self.validate(doc,Fraction(int(np.ceil(8*(h+.45))),8),False,prior)
            if rr:
                r,b=rr
                if r>prior:
                    doc.update(ratio=str(r),budget=str(b),area=float(r)*pi*pi,source=p.name,profiles=[int(s[-1]) for s in self.starts])
                    put(f/('proof-'+p.stem+'.json'),doc);put(dest,doc);print('Exact 192-pair certificate',doc['area'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='level192');p.add_argument('--audit',action='store_true');p.add_argument('--verify',type=Path);p.add_argument('--workers',type=int,default=3)
    o=p.parse_args();m=Model(o);m.audit() if o.audit or o.verify else m.train()
