import nested24 as f
from fixed24 import D,P,put,action
import numpy as np
from math import pi
from fractions import Fraction
from pathlib import Path
import ctypes,json,time,argparse
def export(m,x):
    v=f.unpack(x[m.n:].reshape(len(f.MODES),2,f.T))[:,:,:f.S,:f.S]
    s,u=np.linalg.eigh(v)
    fac=np.rint(f.H*u*np.sqrt(np.maximum(s,0))[...,None,:]).astype(np.int64)
    return dict(delta=np.rint(P*x[:m.n]).astype(int).tolist(),factors=fac.tolist())
def unpack(m,doc):
    fac=np.asarray(doc['factors'],np.int64);delta=np.asarray(doc['delta'],np.int64)
    assert delta.shape==(m.n,) and int(abs(delta).max())<2**24
    assert fac.shape==(len(f.MODES),2,f.S,f.S) and int(abs(fac).max())<2**22
    psd=fac@fac.transpose(0,1,3,2)
    pos=np.zeros((len(f.MODES),2,f.S+1,f.S+1),np.int64);pos[:,:,:f.S,:f.S]=psd
    diff=(pos[:,0]-pos[:,1])[:,f.GA[:,None],f.GA]*m.orient
    tot=(pos[:,0]+pos[:,1])[:,f.GA[:,None],f.GA]*m.orient
    den=f.L*f.H**2
    assert (len(f.MODES)*max(int(abs(f.C).max()),int(abs(f.Q).max()))*
            max(int(abs(diff).max()),int(abs(tot).max()))*P+den)<2**63
    odd=(P*np.einsum('kd,kab->dab',f.C[:,1::2],diff)+den//2)//den
    k=(P*np.einsum('kd,kab->dab',f.Q,tot)+den//2)//den
    for v in range(4,20):k[0,v,v]+=12
    w=m.frozen+np.r_[0,delta][m.slot]
    w[1::2]+=odd.repeat(2,1).repeat(2,2)
    assert all(int(abs(v).max())<2**25 for v in (w,k))
    return [(w,np.zeros_like(w)),(np.ascontiguousarray(w[::2,::2,::2]),np.ascontiguousarray(k))]
def quick(t,tab,pool,cap):
    w,k=tab
    name='verifymixed' if t==0 else 'verifymixed12'
    lib=ctypes.CDLL(str(D/(name+'.dylib')))
    fn=getattr(lib,name);p=ctypes.c_void_p
    fn.argtypes=[p,p,p,ctypes.c_int,ctypes.c_int,ctypes.c_int64,p]
    left=np.arange(len(pool))
    for sweep in (10,75):
        nos=[]
        for j in range(0,len(left),50000):
            ids=left[j:j+50000];r=np.ascontiguousarray(pool[ids],np.uint8);out=np.zeros(len(ids),np.uint8)
            fn(w.ctypes.data,k.ctypes.data,r.ctypes.data,len(r),sweep,int(2*P*cap/(1+t)),out.ctypes.data)
            nos.extend(ids[out==0])
        left=np.array(nos,int)
        if not len(left):break
    return left
def gram(t,tab,r,d,cap):
    w,k=tab;n=len(r);i,j=np.triu_indices(n,1)
    diag=np.maximum(0,np.ceil(d*P)).astype(np.int64)
    extra=(int(2*P*cap/(1+t))-int(diag.sum()))//n
    if extra<0:return False
    re=np.zeros((n,n),np.int64);im=re.copy()
    re[i,j]=re[j,i]=-k[j-i,r[i],r[j]];im[i,j]=w[j-i,r[i],r[j]];im[j,i]=-im[i,j]
    re[np.diag_indices(n)]=diag+extra-k[0,r,r]
    h=re+1j*im;gap=np.linalg.eigvalsh(h)[0]*.65
    if gap<=0:return False
    scale=32768
    try:l=np.linalg.cholesky(h-gap*np.eye(n))*scale
    except np.linalg.LinAlgError:return False
    a=np.rint(l.real).astype(np.int64);b=np.rint(l.imag).astype(np.int64)
    assert 2*n*max(int(abs(a).max()),int(abs(b).max()))**2<2**63
    assert int((a*a+b*b).sum(1).max())<2**60
    assert max(int(abs(re).max()),int(abs(im).max()))*scale**2<2**60
    re=scale**2*re-a@a.T-b@b.T;im=scale**2*im-b@a.T+a@b.T
    assert n*(int(abs(re).max())+int(abs(im).max()))<2**62
    return bool(np.all(re.diagonal()>=(abs(re)+abs(im)).sum(1)-abs(re.diagonal())))
def validate(m,doc,pools,cap,strict,prior=None):
    tabs=unpack(m,doc);act=action(tabs[0][0])
    for t,(tab,pool) in enumerate(zip(tabs,pools)):
        left=quick(t,tab,pool,cap)
        print('profile type',t,'remaining',len(left),flush=True)
        if len(left) and not strict:
            path=f.FOLDER/f'difficult{t}.npy';old=np.load(path) if path.exists() else np.empty(0,int)
            tmp=f.FOLDER/f'pending{t}.npy';np.save(tmp,np.unique(np.r_[old,left[:350]]));tmp.replace(path)
            if len(left)>100000:return
        float_tab=[v/P for v in tab]
        for j in left:
            row=pool[j];d,_,_=f.precise(float_tab,row,.001)
            if gram(t,tab,row,d,cap):continue
            if strict:raise ValueError(('failed',t,j))
            cap=max(cap,Fraction(int(np.ceil(16*((t+1)*d.sum()/2+.1))),16))
            while not gram(t,tab,row,d,cap):cap+=1
            if prior is not None and act/cap<=prior:return
    return act/cap,cap
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--verify',type=Path);args=ap.parse_args()
    m=f.Model();pools=f.pool_pair();f.mode_proof()
    if args.verify:
        doc=json.loads(args.verify.read_text())
        ratio,b=validate(m,doc,pools,Fraction(doc['budget']),True)
        assert str(ratio)==doc['ratio']
        print('Exact nested replay passed',ratio,float(ratio)*pi*pi,flush=True);return
    tried=set();dest=f.FOLDER/'verified.json'
    while time.time()<1796045240:
        choices=[]
        for p in f.FOLDER.glob('scan-*.npz'):
            if p not in tried:
                try:
                    with np.load(p) as z:choices.append((float(z['estimate']),p))
                except (OSError,ValueError):pass
        if not choices:time.sleep(15);continue
        score,p=max(choices);tried.add(p)
        prior=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else Fraction('591822619/962297856')
        if score<float(prior)*pi*pi+.0004:continue
        z=np.load(p);doc=export(m,z['x'])
        cap=Fraction(int(np.ceil(8*(float(z['high'])+.2))),8)
        print('Testing',p.name,score,flush=True)
        result=validate(m,doc,pools,cap,False,prior)
        if result:
            ratio,b=result;print('Verified',float(ratio)*pi*pi,b,flush=True)
            if ratio>prior:
                doc.update(budget=str(b),ratio=str(ratio),area=float(ratio)*pi*pi,profiles=list(map(len,pools)),source=p.name)
                put(f.FOLDER/('proof-'+p.stem+'.json'),doc);put(dest,doc)
if __name__=='__main__':main()
