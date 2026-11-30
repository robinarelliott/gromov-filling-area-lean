"""Joint 96-pair calibration with a directly enumerable set of additional interior coefficient orbits."""
from pathlib import Path
import argparse,ctypes,hashlib,json,shutil,sys,time
import numpy as np
from scipy import sparse
import clarabel
from math import pi
from fixed24 import D,P,action,put
from dense_circle import cells
from fringe_count import orb
from nested24 import precise
import level96 as f,judge96
original=f.Model
class Model(original):
    def __init__(self,o):
        folder=D/o.output;folder.mkdir(exist_ok=True);dest=folder/'parent48.json'
        if not dest.exists():shutil.copyfile(D/'correct96'/'parent48.json',dest)
        super().__init__(o);self.radial_projection=False;self.oldlen=len(self.c);co=[];base=self.w96
        stem=D/'words'/'fringe96-q1-c900000';spec=stem.with_suffix('.spec')
        for line in spec.read_text().splitlines():
            d,a,b,_=map(int,line.split());u,v=95-a,95-b
            if min(a,b,u,v)<3:continue
            assert orb(96,96,d,a,b)==(d,a,b);ix=base+len(co)+1;pay=0
            for h,s,t in {(d,a,b),(d,b,a),(d,u,v),(d,v,u),(96-d,b,u),(96-d,u,b),(96-d,v,a),(96-d,a,v)}:
                margin=min(h-abs(s-t),s+t+1-h,191-h-s-t);assert margin>=0 and self.sl96[h,s,t]==0
                self.sl96[h,s,t]=ix;pay+=(96-h)*(1+int(margin>0))
            co.append(pay)
        self.c=np.r_[self.c,np.array(co)/(4.*96**2)];self.w96+=len(co);self.extra=len(co)
        rows=np.memmap(stem.with_suffix('.bin'),np.uint8,'r').reshape(-1,96);lo=np.searchsorted(rows[:,0],3)
        self.pools[0].append(rows[lo:]);self.starts[0]=np.cumsum([0]+list(map(len,self.pools[0])))
        self.coverage_digest=hashlib.sha256(spec.read_bytes()).hexdigest()
        print('Additional interior orbits',self.extra,'complete extra profiles',len(rows)-lo,flush=True)
    def expand_original(self,x):return np.r_[x,np.zeros(self.extra)]
    def initial(self):
        paths=sorted((D/'correct96').glob('scan-*.npz'),key=lambda p:float(np.load(p)['estimate']),reverse=True)
        return np.r_[np.load(paths[0])['x'],np.zeros(self.extra)]
def train(m):
    folder=m.folder;bankfile=folder/'hull.npz';rng=np.random.default_rng(640195)
    if bankfile.exists():V=np.load(bankfile)['v']
    elif hasattr(m,'training_basis'):
        V=m.training_basis();np.savez_compressed(bankfile,v=V)
    else:
        src=D/'correct96';scans=sorted(src.glob('scan-*.npz'),key=lambda p:float(np.load(p)['estimate']),reverse=True)
        choose=list(dict.fromkeys(scans[:9]+[p for p in scans if 60000<=int(p.stem[5:])<70000][:10]+[p for p in scans if int(p.stem[5:])>=80000][:8]+[src/'scan-60014.npz']))
        V=np.array([m.expand_original(np.load(p)['x']) for p in choose]);np.savez_compressed(bankfile,v=V,sources=[p.name for p in choose])
    free=getattr(m,'free_ids',np.arange(len(m.c)-m.extra,len(m.c)));nv=len(V);nd=len(free);act=V@m.c;obj=np.r_[act-act[0],m.c[free]];n=len(obj);base=float(action(m.parent));floor=float(m.budget);state=folder/'hull-state.npz'
    if state.exists():
        z=np.load(state);x,A,ctr,step,best=(z[k] for k in ('x','A','ctr','step','best'));step=int(step);best=float(best)
    else:x=np.r_[np.full(nv,1/nv),np.zeros(nd)];A=np.empty((0,n));ctr=x.copy();step=0;best=0.
    hard=[{},{}];active=[np.arange(48),np.arange(24)]
    while time.time()<1796045240 and not (folder/'stop').exists():
        u=x[:nv]@V;u[free]+=x[nv:];tabs=m.tables(u);hi=floor
        for t in (0,1):
            pp=[active[t],m.starts[t][:-1]];exact=set(m.starts[t][:-1])
            for family in (m.folder,D/'correct96'):
                for path in (family/f'hard{t}.npy',family/f'stress-latest{t}.npy',family/'exact'/f'difficult{t}.npy',family/'paired'/f'difficult{t}.npy'):
                    if path.exists():
                        rs=np.load(path);pp.append(rs);exact.update(rng.choice(rs,min(len(rs),6),replace=False));exact.update(rs[:3])
            scout=m.folder/f'scout-{t}.npy'
            if scout.exists():
                priority=np.load(scout);pp.append(priority);exact.update(priority[:22])
            for h,size in enumerate(np.diff(m.starts[t])):pp.append(m.starts[t][h]+rng.integers(size,size=min(size,12500 if step%6==0 else 2700)))
            ids=np.unique(np.concatenate(pp));rr=m.extract(t,ids);v=m.scan(t,tabs,rr,12,False)[0];kk=np.argsort(v)[-100:];ids=ids[kk];rr=rr[kk];v,im,re=m.scan(t,tabs,rr,80,True)
            sl=np.argsort(v)[-30:];exact.update(ids[sl[-8:]]);ranked=sorted(((z@x,i) for i,z in hard[t].items()),reverse=True);exact.update(i for _,i in ranked[:12])
            ii=np.array(sorted(exact),int);er=m.extract(t,ii);tf=tabs[1:] if t else (tabs[0],np.broadcast_to(0.,tabs[0].shape));zz=[precise(tf,r,.002) for r in er]
            hi=max(hi,float(v.max()),max(z[0].sum()/(2 if t else 4) for z in zz))
            ff,raw=m.cuts(t,np.vstack([rr[sl],er]),np.vstack([im[sl],[z[1] for z in zz]]),np.vstack([re[sl],[z[2] for z in zz]]))
            feat=np.c_[ff@V.T+raw[:,None]-floor,ff[:,free]];assert np.max(abs((feat@x+floor)[:len(sl)]-v[sl]))<.3
            for idx,z in zip(ii,feat[len(sl):]):hard[t][idx]=z
            A=np.vstack([A,feat]);active[t]=ids[sl]
        score=(base+m.c@u)*pi*pi/hi
        if step%4==0:
            print('extended 96',step,'robust sample',score,'norm',hi,flush=True);p=folder/'new.npz';np.savez_compressed(p,x=u,high=hi,estimate=score);p.replace(folder/f'scan-{step:05}.npz')
            if score>best:best=score;ctr=x.copy()
        if step%5==0:
            p=folder/'next.npz';np.savez_compressed(p,x=x,ctr=ctr,A=A,step=step,best=best);p.replace(state)
        if len(A)>4200:
            keep=np.union1d(np.argsort(A@x)[-1400:],np.argsort(A@ctr)[-1100:]);A=A[keep]
        rad=30+min(160,step*.8);lo=np.r_[np.zeros(nv),ctr[nv:]-rad,0.];up=np.r_[np.ones(nv),ctr[nv:]+rad,5000.]
        mat=sparse.vstack([np.r_[np.ones(nv),np.zeros(nd+1)][None,:],sparse.hstack([sparse.csr_matrix(A),-np.ones((len(A),1))]),sparse.eye(n+1),-sparse.eye(n+1)],format='csc')
        rho=max(.000005,.00008/(1+step/40));reg=np.r_[np.full(nv,.0004),np.full(nd,rho)];ss=clarabel.DefaultSettings();ss.verbose=False;ss.max_threads=1;ss.max_iter=70
        sol=clarabel.DefaultSolver(sparse.diags(np.r_[reg,1e-9],format='csc'),np.r_[-obj-reg*ctr,.622],mat,
                 np.r_[1.,np.zeros(len(A)),up,-lo],[clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(len(A)+2*(n+1))],ss).solve()
        assert sol.x is not None and np.isfinite(sol.x).all() and 'Infeasible' not in str(sol.status)
        x=.4*x+.6*np.array(sol.x[:-1]);step+=1
if __name__=='__main__':
    if '--audit' in sys.argv or '--verify' in sys.argv:
        if '--audit' in sys.argv:sys.argv.remove('--audit')
        f.Model=Model;judge96.main()
    else:
        p=argparse.ArgumentParser();p.add_argument('--output',default='extended96');o=p.parse_args();train(Model(o))
