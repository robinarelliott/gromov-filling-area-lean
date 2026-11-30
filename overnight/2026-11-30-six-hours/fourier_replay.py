"""Integer certificate for the interleaved 48-anchor Fourier construction."""
import fourier_lift as f
from fixed24 import P,D,cases,design,weights,action,put
from fixed_replay import structured
from fractions import Fraction
from math import pi
from pathlib import Path
import ctypes, time, json, argparse
import numpy as np
from scipy.linalg import cholesky
H=1024
def exported(x):
    slot,coeff=design()
    n=len(coeff)
    cones=f.unpack(x[n:].reshape(len(f.MODES),2,f.T))[:,:,:f.S,:f.S]
    val,u=np.linalg.eigh(cones)
    factors=np.rint(u*np.sqrt(np.maximum(val,0))[...,None,:]*H).astype(np.int64)
    return dict(delta=np.rint(P*x[:n]).astype(int).tolist(),factors=factors.tolist())
def reconstruct(proof):
    slot,_=design()
    base=weights()
    delta=np.asarray(proof['delta'],np.int64)
    assert delta.shape==(slot.max(),) and abs(delta).max()<2**23
    table=base+np.r_[0,delta][slot]
    factors=np.asarray(proof['factors'],np.int64)
    assert factors.shape==(len(f.MODES),2,f.S,f.S)
    assert int(abs(factors).max())<2**22
    psd=factors@factors.transpose(0,1,3,2)
    total=psd.sum(1)
    # Guarantee pre-rounding arithmetic stays within signed int64.
    assert len(f.MODES)*int(abs(f.Q).max())*int(abs(total).max())*P<2**62
    den=f.L*H**2
    kernel=np.einsum('kd,kab->dab',f.Q,total,dtype=np.int64)*P
    k=(kernel+den//2)//den
    # Within a profile the entrywise rounding error is at most one half in
    # these integer units. There are 24 anchors and we add 12 on the diagonal.
    mask=np.zeros((24,f.S+1,f.S+1),np.int64);mask[:,:f.S,:f.S]=k
    for i in range(f.S):mask[0,i,i]+=12
    real=np.ascontiguousarray(mask[:,f.G[:,None],f.G])
    diff=(psd[:,0]-psd[:,1])[:,f.A,f.B]
    cross=sum(int(a)*int(b) for a,b in zip(diff.flat,f.SURFACE.flat))
    effective=action(table)+Fraction(cross,4*48**2*den)
    return table,real,effective
def raw_check(w,k,rows,budget):
    assert w.shape==k.shape==(24,48,48) and max(int(abs(w).max()),int(abs(k).max()))<2**25
    assert rows.shape[1]==24 and rows.min()>=0 and rows.max()<48
    lib=ctypes.CDLL(str(D/'verifymixed.dylib'))
    p=ctypes.c_void_p
    lib.verifymixed.argtypes=[p,p,p,ctypes.c_int,ctypes.c_int,ctypes.c_int64,p]
    left=np.arange(len(rows))
    for sweeps in (10,70):
        nos=[]
        for start in range(0,len(left),30000):
            ids=left[start:start+30000];r=np.ascontiguousarray(rows[ids],np.uint8)
            out=np.empty(len(r),np.uint8)
            lib.verifymixed(w.ctypes.data,k.ctypes.data,r.ctypes.data,len(r),sweeps,int(2*P*budget),out.ctypes.data)
            nos.extend(ids[out==0])
        left=np.array(nos,int)
        if not len(left):break
    print('Remaining for integer Gram check',len(left),flush=True)
    return left
def integer_gram(w,k,row,d,cap):
    ii,jj=f.I,f.J
    re=np.zeros((24,24),np.int64);im=re.copy()
    re[ii,jj]=re[jj,ii]=-k[jj-ii,row[ii],row[jj]]
    im[ii,jj]=w[jj-ii,row[ii],row[jj]];im[jj,ii]=-im[ii,jj]
    diag=np.maximum(0,np.ceil(d*P)).astype(np.int64)
    inc=(int(2*P*cap)-int(diag.sum()))//24
    if inc<0:return False
    re[np.diag_indices(24)]=diag+inc-k[0,row,row]
    h=re+1j*im
    margin=np.linalg.eigvalsh(h)[0]*.65
    if margin<=0:return False
    scale=32768
    try:l=np.linalg.cholesky(h-margin*np.eye(24))*scale
    except np.linalg.LinAlgError:return False
    a=np.rint(l.real).astype(np.int64);b=np.rint(l.imag).astype(np.int64)
    assert 48*max(int(abs(a).max()),int(abs(b).max()))**2<2**63
    assert int((a*a+b*b).sum(1).max())<2**60
    assert max(int(abs(re).max()),int(abs(im).max()))*scale**2<2**60
    r=scale**2*re-a@a.T-b@b.T
    s=scale**2*im-b@a.T+a@b.T
    assert 24*(int(abs(r).max())+int(abs(s).max()))<2**62
    return bool(np.all(r.diagonal()>=(abs(r)+abs(s)).sum(1)-abs(r.diagonal())))
def check(proof,pool,cap,strict):
    w,k,act=reconstruct(proof)
    assert cap>=9789
    rem=raw_check(w,k,pool,cap)
    if not strict and len(rem):
        dest=f.FOLDER/'difficult.npy';old=np.load(dest) if dest.exists() else np.zeros(0,int)
        tmp=f.FOLDER/'difficult-stage.npy';np.save(tmp,np.unique(np.r_[old,rem[:200]]));tmp.replace(dest)
    if len(rem)>60000 and not strict:return
    wt=w/P;kt=k/P
    for j in rem:
        d,_,_=f.precise(wt,kt,pool[j],.001)
        if integer_gram(w,k,pool[j],d,cap):continue
        if strict:raise ValueError(('failed',j))
        cap=max(cap,Fraction(int(np.ceil(16*(d.sum()/2+.12))),16))
        while not integer_gram(w,k,pool[j],d,cap):cap+=1
    return act/cap,cap
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',type=Path)
    args=parser.parse_args()
    f.verify_modes()
    pool=cases()
    if args.verify:
        proof=json.loads(args.verify.read_text())
        ratio,cap=check(proof,pool,Fraction(proof['budget']),True)
        assert str(ratio)==proof['ratio']
        print('Replayed',len(pool),'profiles and 12 exact Fourier allowances',ratio,float(ratio)*pi*pi,flush=True)
        return
    dest=f.FOLDER/'verified.json';tried=set()
    while time.time()<1796045240:
        choices=[]
        for p in f.FOLDER.glob('scan-*.npz'):
            if p not in tried:
                try:
                    with np.load(p) as z:choices.append((float(z['estimate']),p))
                except (ValueError,OSError):pass
        if not choices:time.sleep(15);continue
        score,src=max(choices);tried.add(src)
        old=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else Fraction('591822619/962297856')
        if score<float(old)*pi*pi+.0003:continue
        z=np.load(src);proof=exported(z['x'])
        cap=max(Fraction(9789),Fraction(int(np.ceil(4*(float(z['high'])+.25))),4))
        print('Checking',src.name,score,flush=True)
        result=check(proof,pool,cap,False)
        if result:
            ratio,cap=result
            print('Verified',float(ratio)*pi*pi,'budget',cap,flush=True)
            if ratio>old:
                proof.update(ratio=str(ratio),area=float(ratio)*pi*pi,budget=str(cap),source=src.name,profiles=len(pool))
                put(f.FOLDER/('proof-'+src.stem+'.json'),proof);put(dest,proof)
if __name__=='__main__':main()
