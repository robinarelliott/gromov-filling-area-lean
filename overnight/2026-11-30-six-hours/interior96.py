"""Extend the 96-pair interior coupling by replacing its redundant outermost gate with a deeper radial band."""
import argparse,sys,shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import level96 as f,replay96 as rp,judge96
from level192 import slots
from fixed24 import D,P,action
from dense_circle import cells
original=f.Model
class Model(original):
    def __init__(self,o):
        dst=D/o.output;dst.mkdir(exist_ok=True);pp=dst/'parent48.json'
        if not pp.exists():shutil.copyfile(D/'correct96'/'parent48.json',pp)
        super().__init__(o);self.legacy=original(SimpleNamespace(output='correct96'));self.oldgate=f.GA.copy()
        dep=np.minimum(np.arange(48),47-np.arange(48));f.GA=np.where((dep>0)&(dep<=3),dep-1,3);self.gates=f.GA
        self.sl48,co=slots(48,3,1);self.w48=len(co);gain=f.new_action()
        self.c=np.r_[co,np.stack([gain,-gain],1).ravel(),self.c[-self.w96:]];self.end=len(self.c)-self.w96
        r=np.memmap(D/'words'/'n48-q1-r3.bin',np.uint8,'r').reshape(-1,48);self.pools[1].append(r);self.starts[1]=np.cumsum([0]+list(map(len,self.pools[1])))
        self.initial_radius=10.;self.max_radius_increment=38.;self.interior_depth=3
    def initial(self):
        src=self.legacy.folder
        paths=sorted(src.glob('scan-*.npz'),key=lambda p:float(np.load(p)['estimate']),reverse=True)
        mixed=[p for p in paths if int(p.stem[5:])>=60000];paths=list(dict.fromkeys(mixed[:4]+paths[:4]))
        xx=[];weights=np.array([cells(96,d) for d in range(96)],np.int64)
        for p in paths:
            old=np.load(p)['x'];f.GA=self.oldgate
            try:b,w,k=self.legacy.tables(old);gr=f.unpack(old[self.legacy.w48:self.legacy.end].reshape(len(f.MODES),2,f.T))
            finally:f.GA=self.gates
            x=np.zeros(len(self.c));v=np.zeros(self.w48+1);v[self.sl48.ravel()]=(w-self.parent/P).ravel();x[:self.w48]=v[1:]
            gg=np.zeros((len(f.MODES),2,3,3));gg[:,:,:2,:2]=gr[:,:,1:3,1:3]
            x[self.w48:self.end]=(gg[:,:,f.A,f.B]*f.sv).ravel()
            b1=self.tables(x)[0];diff=(b-b1)*weights;sums=np.zeros(self.w96+1);den=sums.copy()
            np.add.at(sums,self.sl96.ravel(),diff.ravel());np.add.at(den,self.sl96.ravel(),weights.ravel())
            x[self.end:]=sums[1:]/den[1:];bi=self.tables(x)[0]
            assert np.max(abs(bi-b)[weights>0])<1e-7,('positive-area transfer',np.max(abs(bi-b)[weights>0]))
            oldinfo=np.load(p);np.savez_compressed(self.folder/f'scan-{26000+len(xx):05}.npz',x=x,high=float(oldinfo['high']),estimate=float(oldinfo['estimate']),transfer=p.name)
            xx.append(x)
        print('Transferred complete physical 96-pair weights in',len(xx),'fitted forms',flush=True)
        for t in (0,1):
            a=[]
            for q in (src/'exact'/f'difficult{t}.npy',src/f'hard{t}.npy'):
                if q.exists():a.extend(np.load(q))
            np.save(self.folder/f'hard{t}.npy',np.unique(a).astype(int))
        return np.mean(xx,axis=0)
def main():
    if '--audit' in sys.argv or '--verify' in sys.argv:
        if '--audit' in sys.argv:sys.argv.remove('--audit')
        f.Model=Model;judge96.main();return
    p=argparse.ArgumentParser();p.add_argument('--output',default='interior96');p.add_argument('--fixed',action='store_true');o=p.parse_args();m=Model(o)
    if o.fixed:
        import fixed96;m.initial();m.extra_seed_pattern="scan-26*.npz";fixed96.run(m)
    else:m.run()
if __name__=='__main__':main()
