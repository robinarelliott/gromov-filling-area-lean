"""Replace an exceptional parity inequality by direct integer bounds on all its compatible full words."""
import ctypes
import numpy as np
from fixed24 import D,P
from parity_exceptions import count
from nested24 import precise
from replay96 import gram
from concurrent.futures import ThreadPoolExecutor
p=ctypes.c_void_p
def words(r,limit):
    a=np.ascontiguousarray(r,np.uint8);amount=count(a,3)
    if amount>limit:return None
    full=np.empty((amount,96),np.uint8)
    fn=ctypes.CDLL(str(D/'parity_words.dylib')).parity96;fn.argtypes=[p,ctypes.c_int,ctypes.c_int,p]
    assert fn(a.ctypes.data,3,amount,full.ctypes.data)==amount
    return full
def check(b,r,cap,limit,workers=3):
    full=words(r,limit)
    if full is None:return None
    n=len(full);trace=int(4*P*cap)
    fn=[]
    for name in ('sparsegram96','gram96_4096_160','verify96'):
        u=ctypes.CDLL(str(D/(name+'.dylib'))).verify96;u.argtypes=[p,p,ctypes.c_int,ctypes.c_int,ctypes.c_int64,p];fn.append(u)
    def local(rr):
        for u,sw in zip(fn,(3,14,75)):
            if not len(rr):return []
            flags=np.empty(len(rr),np.uint8);u(b.ctypes.data,rr.ctypes.data,len(rr),sw,trace,flags.ctypes.data);rr=np.ascontiguousarray(rr[flags==0])
        return rr
    zero=np.broadcast_to(0,b.shape);tf=(b/P,np.broadcast_to(0.,b.shape))
    with ThreadPoolExecutor(max_workers=workers) as th:
        for left in th.map(local,[full[s:s+6500] for s in range(0,n,6500)]):
            for row in left:
                d=precise(tf,row,.001)[0]
                if not gram((b,zero),row,d,trace):return False
    return True
