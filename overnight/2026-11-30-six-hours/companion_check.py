"""Condition a parity certificate on every compatible odd profile, then check unresolved fibres directly."""
from fractions import Fraction
from math import ceil
import numpy as np,ctypes
from fixed24 import D,P
from nested24 import precise
from replay96 import gram,CHARGE
p=ctypes.c_void_p
def partner(a,limit,want=True):
    f=ctypes.CDLL(str(D/'companions.dylib')).partners96;f.argtypes=[p,ctypes.c_int,ctypes.c_int,p]
    a=np.ascontiguousarray(a,np.uint8);n=f(a.ctypes.data,3,limit,None)
    if not want:return n
    if n>limit:return None
    z=np.empty((n,48),np.uint8);assert f(a.ctypes.data,3,limit,z.ctypes.data)==n;return z
def lifts(a,b,limit,rng=None):
    co=np.empty(96,int);co[::2]=a;co[1::2]=b;ls=np.zeros(96,np.int8);us=np.ones(96,np.int8)
    ls[co==1]=1;us[co==46]=0
    assert np.all((co>=1)&(co<=46))
    for j in range(96):
        k=(j+1)%96;v=(47-co[0] if j==95 else co[k])-co[j]
        if v:
            assert abs(v)==1;left=int(v==1);right=1-left if k else left
            ls[j]=max(ls[j],left);us[j]=min(us[j],left);ls[k]=max(ls[k],right);us[k]=min(us[k],right)
    if np.any(ls>us):return np.empty((0,96),np.uint8)
    free=np.flatnonzero(ls<us)
    total=1<<len(free)
    if total>limit and rng is None:return None
    part=np.tile(2*co+ls,(min(total,limit),1)).astype(np.uint8)
    if len(free):
        bits=rng.integers(0,2,(len(part),len(free)),dtype=np.uint8) if total>limit else ((np.arange(len(part),dtype=np.int64)[:,None]>>np.arange(len(free)))&1).astype(np.uint8)
        part[:,free]+=bits
    return part
def native(tab,rr,budget,mixed):
    left=np.arange(len(rr));addr=[x.ctypes.data for x in tab]
    seq=(('sparsemixed48','verifymixed48',3),('fastmixed48','verifymixed48',16),('verifymixed48','verifymixed48',75)) if mixed else (('sparsegram96','verify96',3),('gram96_4096_160','verify96',15),('verify96','verify96',75))
    trace=int(2*P*budget)
    for name,func,sw in seq:
        if not len(left):break
        f=getattr(ctypes.CDLL(str(D/(name+'.dylib'))),func);f.argtypes=[p]*((3 if mixed else 2))+[ctypes.c_int,ctypes.c_int,ctypes.c_int64,p]
        r=np.ascontiguousarray(rr[left]);flags=np.empty(len(r),np.uint8);f(*addr,r.ctypes.data,len(r),sw,trace,flags.ctypes.data);left=left[flags==0]
    return left
def check(full,w,k,a,d,cap,limit=120000):
    bs=partner(a,limit)
    if bs is None:return
    ua=Fraction(ceil(32*(float(d.sum())/2+.06)),32)
    while not gram((w,k),a,d,2*P*ua):ua+=Fraction(1,8)
    other=2*(cap-CHARGE)-ua;left=native((w,k),bs,other,True)
    if len(left)>3500:return
    tf=(w/P,k/P);df=(full/P,np.broadcast_to(0.,full.shape));zero=np.broadcast_to(0,full.shape);num=0
    for i in left:
        b=bs[i];dg=precise(tf,b,.001)[0]
        if gram((w,k),b,dg,2*P*other):continue
        ff=lifts(a,b,300000-num)
        if ff is None:return
        num+=len(ff)
        for j in native((full,),ff,2*cap,False):
            row=ff[j];diag=precise(df,row,.001)[0]
            if not gram((full,zero),row,diag,4*P*cap):return False
    return len(bs),num
if __name__=='__main__':
    from types import SimpleNamespace
    from pair_full import words
    import level96 as f
    m=f.Model(SimpleNamespace(output='correct96'))
    for ix in (9154,141935,140341,269959,217443,234331,0,9153):
        a=m.extract(1,np.array([ix]))[0];n=partner(a,120000000,False);print('index',ix,'partners',n,flush=True)
        if ix==9154:
            full=words(a,200000);b=partner(a,200000);bb=np.ascontiguousarray(full[:,1::2]//2)
            known=np.unique(bb.view('V48').ravel());assert np.array_equal(known,b.view('V48').ravel())
            alln=0
            for row in b:
                z=lifts(a,row,200000);assert np.all(np.abs(np.diff(np.c_[z,95-z[:,:1]].astype(int),axis=1))<=1);alln+=len(z)
            assert alln==len(full);print('Independent individual-fibre and total counts agree',alln,flush=True)
