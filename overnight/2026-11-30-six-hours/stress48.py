"""Separate outer candidates by moving individual step deficits in boundary words."""
from strong48 import *
from nested24 import precise
from pathlib import Path
from math import pi
import numpy as np
def canon(row):
    n=len(row);lo=int(min(np.min(row),n-1-np.max(row)))
    ext=np.r_[row,n-1-row]
    variants=[ext[(pos+s*np.arange(n))%(2*n)] for pos in np.flatnonzero(ext==lo) for s in (-1,1)]
    return np.frombuffer(min(v.astype(np.uint8).tobytes() for v in variants),np.uint8)
def neighbors(row):
    rr=canon(row).astype(np.int16);n=len(rr);k=int(rr[0])
    losses=1-np.diff(np.r_[rr,n-1-k])
    assert np.all((losses>=0)&(losses<=2)) and sum(losses)==2*k+1
    a,b=np.meshgrid(np.flatnonzero(losses),np.flatnonzero(losses<2),indexing='ij')
    a,b=a.ravel(),b.ravel();ok=a!=b;a,b=a[ok],b[ok]
    v=np.tile(losses,(len(a),1));v[np.arange(len(a)),a]-=1;v[np.arange(len(b)),b]+=1
    rows=np.full((len(a),n),k,np.int16);rows[:,1:]=k+np.cumsum(1-v[:,:-1],axis=1,dtype=np.int16)
    valid=np.all((rows>=k)&(rows<n-k),axis=1)
    return rows[valid].astype(np.uint8)
def anyscan(m,big,rows,sweeps):
    pool=np.ascontiguousarray(rows,np.uint8);w=np.ascontiguousarray(big/P,np.float32)
    val=np.empty(len(rows),np.float32);dummy=np.empty(1,np.float32)
    m.outer.kernel(w.ctypes.data,pool.ctypes.data,len(rows),sweeps,val.ctypes.data,dummy.ctypes.data,0)
    return val
class Lookup:
    def __init__(self,outer):
        self.m=outer;self.small=[]
        for p in outer.pool[:2]:self.small.append({row.tobytes():i for i,row in enumerate(p)})
    def id(self,row):
        row=canon(row);k=int(row[0]);p=self.m.pool[k]
        if k<2:ix=self.small[k][row.tobytes()]
        elif hasattr(p,'lookup'):ix=p.lookup(row)
        else:
            fields=p.view('V48').reshape(-1)
            ix=int(np.searchsorted(fields,np.void(row.tobytes())))
            assert ix<len(p) and np.array_equal(p[ix],row)
        return ix+int(self.m.starts[k])
def readids(path):
    return np.load(path) if path.exists() else np.zeros(0,int)
def storeids(path,ids,suffix):
    temp=path.with_name(path.stem+suffix+'.npy');np.save(temp,np.array(ids,int));temp.replace(path)
def go(o,m):
    rng=np.random.default_rng(59064);look=Lookup(m.outer);folder=m.folder
    record=folder/'stress-rows.npy';bank=set(map(int,readids(record)));step=0
    while time.time()<1796045240 and not (folder/'stop').exists():
        scans=sorted(folder.glob('scan-*.npz'),key=lambda p:p.stat().st_mtime,reverse=True)
        if not scans:time.sleep(10);continue
        latest=scans[0]
        if step%3==1:
            latest=max(scans[:15],key=lambda p:float(np.load(p)['estimate']))
        try:
            with np.load(latest) as z:x=z['x']
        except (ValueError,OSError):continue
        w,k,big=make(m,export(m,x))
        bank.update(map(int,readids(folder/'hard0.npy')));bank.update(map(int,readids(folder/'exhaustive'/'difficult.npy')))
        bank.update(map(int,readids(folder/'audit48-rows.npy')))
        scope=[np.array(sorted(bank),int)]
        for g,pool in enumerate(m.outer.pool):
            scope.append(m.outer.starts[g]+rng.integers(len(pool),size=min(16000,len(pool))))
        ids=np.unique(np.concatenate(scope));vals=m.outer.scan(big,ids,15,False)[0]
        picks=ids[np.argsort(vals)[-30:]]
        seeds=m.outer.extract(picks);out=[]
        for it in range(4):
            pool=np.unique(np.vstack([seeds,*[neighbors(r) for r in seeds]]),axis=0)
            sc=anyscan(m,big,pool,14)
            ind=np.argsort(sc)[-80:];sc=anyscan(m,big,pool[ind],75)
            hi=ind[np.argsort(sc)[-24:]]
            out.extend(pool[hi]);seeds=np.vstack([pool[hi[-14:]],pool[rng.choice(ind,6,replace=False)]])
        rowids=np.unique([look.id(r) for r in out]);bank.update(map(int,rowids))
        # Retain the bank internally and share compact sets of current maximizers.
        rb=np.array(sorted(bank),int);v=m.outer.scan(big,rb,80,False)[0];top=rb[np.argsort(v)[-60:]]
        if len(bank)>1800:bank=set(map(int,rb[np.argsort(v)[-1200:]]))
        storeids(record,sorted(bank),'-staging')
        storeids(folder/'stress-latest.npy',top,'-staging')
        path=folder/'hard0.npy';prev=readids(path)
        storeids(path,np.union1d(prev,top),'-stress')
        tf=(big/P,np.zeros_like(big))
        norm=max(precise(tf,r,.002)[0].sum()/4 for r in m.outer.extract(top[-12:]))
        print(latest.name,'stress estimate',float(action(big)/2)*pi*pi/max(float(m.parent_budget),norm),'norm',norm,'bank',len(bank),flush=True)
        step+=1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='strong48d3');p.add_argument('--depth',type=int,default=3)
    o=p.parse_args()
    if o.depth==4:
        from deep48 import Deep
        m=Deep(o)
    else:m=Strong(o)
    go(o,m)
