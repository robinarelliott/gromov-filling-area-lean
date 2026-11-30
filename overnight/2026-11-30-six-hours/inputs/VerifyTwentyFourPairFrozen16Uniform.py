from fractions import Fraction
from math import isqrt,pi
import base64,json,hashlib
import numpy as np
P=2048
ACTION=Fraction(587145653,98304)
BUDGET=Fraction(19902141,2048)
RATIO=Fraction(587145653,955302768)
def orbit(bins, gap, a, b):
    ca, cb = bins-1-a, bins-1-b
    return min((gap,a,b),(gap,b,a),(gap,ca,cb),(gap,cb,ca),
               (24-gap,b,ca),(24-gap,ca,b),(24-gap,cb,a),(24-gap,a,cb))

def weight_key(gap, a, b):
    depth = min(a,b,47-a,47-b)
    short = min(gap,24-gap)
    if depth<3 or (depth==3 and short<=4):
        bins = 48
    elif depth<6:
        bins = 24
    else:
        bins = 12
    if bins==12 and short%2 and depth>=12:
        return (bins,short,-1,-1)
    width = 48//bins
    return (bins,)+orbit(bins,gap,a//width,b//width)

def boundary_cells(gap):
    # Twice the cell areas inside the pair's boundary parallelogram.
    i,j = np.indices((48,48))
    corners = sum(((abs(i+a-j-b)<=2*gap) &
                   (abs(i+a+j+b-48)<=48-2*gap)).astype(int)
                  for a in (0,1) for b in (0,1))
    return np.maximum(0,corners-2)

positions=(0,3,4,6,7,8,10,11,12,15,16,19,22,23,24,25)
values=(8118,8829,8900,9458,9882,10039,10689,10823,11414,12541,13100,14174,14768,15420,15615,16066)
M=[]
for left,right,a,b in zip(positions,positions[1:],values,values[1:]):
 for k in range(left,right):
  M.append(round(Fraction((right-k)*a+(k-left)*b,right-left)))
M.append(values[-1])
MAP=np.array([171,173,121,150,203,157,180,187,165,136,247,228,199,205,173,233,223,214,191,169,90,88,116,131,181,161,19,208,212,221,197,220,196,142,109,194,207,144,220,217,218,190,178,164,187,210,200,216,231,215,240,227,246,258,256,235,266,239,335,305,334,312,287,297,290,263,282,248,250,263,261,284,264,269,252,232,195,225,237,245])
SEL="AAECAwQFVlZXUVhTWVkKCwwNDgEPEA0REhMFFBVmUmZnZxgEGRobBhMOBBEcExAdHhMfIBMIBWRSFVNTZnFyUlUUFBQUFyMkBCUbJicHFQsQDA4TKBIZBRkFGgkhIWdkFRYiIiIiKSoDZCsjLA4IIy0NLi4rHygnKC8vUyIaZFVjFRplZGpyAx8JHjAgMTIzNDUcDTY3LTg2OSgDGxgYBhcSJGQJAwQEA2kYDSkrKi4EDCMDZiElAmZlFxcFVQEGAQUSEiASGBcFISElFRgFIQByAwgDAiUAByoDAwIXCRZSExQUGXUTDiUbLzo7PD0+P0BBQkFDRDB/RTMNRkdISDk+SUk0D0oxSzRMIU0QTk1NHjFPRDc3JAQyTCgPKWYCMDATE1ksAA0vCAgaZxEfAAQxExcHBwQEZC8uEy0jGSobGyMjBRgGGisOFVkCAhkZFxgOFA4IFwAsLA4OIQ4BFysIFCUCAiEhFyorFw4DagUAAAMDIg4rFisFFCIhIRcXIgACCBkODg=="
def decode():
 keys=sorted({weight_key(d,int(a),int(b)) for d in range(1,24) for a,b in zip(*np.nonzero(boundary_cells(d)))})
 signs=iter(base64.b64decode(SEL,validate=True));out=[]
 for key in keys:
  _,d,a,b=key
  if a==-1:
   w=[1069,3135,4987,6499,7568,8122][d//2]
  else:
   j=next(signs);e,k=divmod(int(MAP[j%80]),26)
   w=(-1 if j>=80 else 1)*round(Fraction(int(M[k]))*Fraction(2)**(e-3))
  out.append(w)
 assert next(signs,None) is None and len(out)==397
 packed=json.dumps([list(k)+[v] for k,v in zip(keys,out)],separators=(',',':')).encode()
 assert len(packed)==7228 and hashlib.sha256(packed).hexdigest()=='b9d493bf5840166177661e9bcc05ff1cbea8b06a36a30882bc7087b1ffdc526c'
 return out
WEIGHTS=decode()
def weight_tables():
    entries = [(d,a,b,weight_key(d,a,b),int(boundary[a,b]))
               for d in range(1,24) for boundary in [boundary_cells(d)]
               for a,b in zip(*np.nonzero(boundary))]
    keys = sorted({key for _,_,_,key,_ in entries})
    values = dict(zip(keys,WEIGHTS,strict=True))
    tables = {n:np.zeros((24,n,n),dtype=np.int64) for n in (12,24,48)}
    by_cell = {}
    twice_action = 0
    for d,a,b,key,area in entries:
        value = values[key]
        twice_action += (24-d)*area*value
        depth = min(a,b,47-a,47-b)
        for bins,threshold in ((48,0),(24,4),(12,6)):
            if depth>=threshold:
                cell = (bins,d,a*bins//48,b*bins//48)
                assert by_cell.setdefault(cell,value)==value
                tables[bins][cell[1:]] = value
    assert Fraction(twice_action,2*48**2*P) == ACTION
    assert ACTION/BUDGET == RATIO
    return tables

def canonical(rows, bins):
    """Select lexicographic minima under signed rotations and reversal."""
    size = rows.shape[1]
    twice = np.concatenate((rows, bins-1-rows),axis=1)
    keep = np.ones(len(rows),dtype=bool)
    positions = np.arange(size)
    for step in (1,-1):
        for shift in range(2*size):
            if step==1 and shift==0:
                continue
            indices = np.flatnonzero(keep & (twice[:,shift]==rows[:,0]))
            if len(indices):
                columns = (shift+step*positions)%(2*size)
                difference = twice[indices[:,None],columns]-rows[indices]
                first = np.argmax(difference!=0,axis=1)
                keep[indices[difference[np.arange(len(indices)),first]<0]] = False
    return rows[keep]

def profiles(size, bins, step, least, root, width=1):
    """Root an integer walk, and retain only which width-cell each step enters."""
    finish = bins-1-root
    def extend(rows, lower, upper):
        j = rows.shape[1]
        if j==size:
            yield canonical(rows,bins//width)
            return
        left = np.maximum(np.maximum(least,lower-step),finish-step*(size-j))
        right = np.minimum(np.minimum(bins-1-least,upper+step),finish+step*(size-j))
        parts, lows, highs = [], [], []
        for digit in range(int(left.min())//width,int(right.max())//width+1):
            a = np.maximum(left,width*digit)
            b = np.minimum(right,width*(digit+1)-1)
            use = np.flatnonzero(a<=b)
            if len(use):
                parts.append(np.column_stack((rows[use],np.full(len(use),digit,dtype=np.int8))))
                lows.append(a[use])
                highs.append(b[use])
        if parts:
            children = np.concatenate(parts)
            low,high = np.concatenate(lows),np.concatenate(highs)
            for start in range(0,len(children),16000):
                sl = slice(start,start+16000)
                yield from extend(children[sl],low[sl],high[sl])
    initial = np.array([root],dtype=np.int8)
    yield from extend(initial[:,None]//width,initial,initial)

def skew_matrices(table, profiles):
    size = profiles.shape[1]
    i, j = np.triu_indices(size, 1)
    matrices = np.zeros((len(profiles), size, size), dtype=np.int64)
    matrices[:, i, j] = table[j - i, profiles[:, i], profiles[:, j]]
    matrices[:, j, i] = -matrices[:, i, j]
    return matrices

K=2**20
def init_int(count,n):
 a=np.broadcast_to(np.eye(n,3,dtype=np.int64),(count,n,3)).copy()*K
 return a,np.zeros_like(a)
def matvec(re,im,x,y):
 return (re@x-im@y+K//2)//K,(re@y+im@x+K//2)//K
def isweeps(re,im,x,y,num):
 rr=re.copy();n=re.shape[1];ii=np.arange(n)
 rr[:,ii,ii]+=(np.abs(re)+np.abs(im)).sum(2)
 # The following row bound guards the int64 matrix products and squared lengths.
 mx=int((np.abs(rr)+np.abs(im)).sum(2).max())+2
 assert 6*mx*mx<2**63 and (K+1)*mx<2**62
 for _ in range(num):
  a,b=matvec(rr,im,x,y);q=(a*a+b*b).sum(2)
  roots=np.fromiter(map(isqrt,q.flat),dtype=np.int64,count=q.size).reshape(q.shape)
  roots=np.maximum(roots,1)[:,:,None]
  x=(K*a+roots//2)//roots;y=(K*b+roots//2)//roots
 return x,y
def schur(re,im,diagonal,precision=32):
 count,n=diagonal.shape
 R=precision*(diagonal[:,:,None]*np.eye(n,dtype=np.int64)-re)
 S=-precision*im
 ids=np.arange(count)
 for m in range(n,0,-1):
  p=R[:,0,0];ok=(p>0)&(np.abs(R).max((1,2))<2**30)&(np.abs(S).max((1,2))<2**30)
  if not ok.all():
   ids,R,S,p=ids[ok],R[ok],S[ok],p[ok]
   if not len(ids):break
  if m==1:break
  x=R[:,1:,0,None];y=S[:,1:,0,None];q=p[:,None,None]
  R=R[:,1:,1:]-(x*x.transpose(0,2,1)+y*y.transpose(0,2,1)+q//2)//q
  S=S[:,1:,1:]-(y*x.transpose(0,2,1)-x*y.transpose(0,2,1)+q//2)//q
  jj=np.arange(m-1);R[:,jj,jj]-=m-1
 good=np.zeros(count,bool);good[ids]=True
 return good
def proof_batch(re,im,limit,can_split=None):
 n=im.shape[1];count=len(im)
 if can_split is None:can_split=np.zeros(count,bool)
 rx=np.broadcast_to(re,im.shape)
 x,y=init_int(count,n);ix=np.arange(count);out=np.zeros(count,bool)
 for it,sweeps in enumerate((28,220,2400,18000)):
  if not len(ix):break
  x[ix],y[ix]=isweeps(rx[ix],im[ix],x[ix],y[ix],sweeps)
  aa,bb=matvec(rx[ix],im[ix],x[ix],y[ix])
  d=np.maximum(0,((x[ix]*aa+y[ix]*bb).sum(2)+K//2)//K)
  pad=(limit[ix]-d.sum(1))//n;d+=pad[:,None]
  good=schur(rx[ix],im[ix],d)
  out[ix[good]]=True
  ix=ix[~good & ((~can_split[ix]) | ((it==0)&(pad>=0)))]
 return out




def core_blocks(coarse):
 i=np.arange(12);d=2*i[None,:]+1-2*i[:,None];C=np.sign(d)*coarse[abs(d),5,5]
 for gap in range(1,24,2):
  cells=boundary_cells(gap).reshape(12,4,12,4).sum((1,3))[3:9,3:9]>0
  assert (coarse[gap,3:9,3:9][cells]==coarse[gap,5,5]).all()
 R=np.array([8204,7912,7094,5792,4096,2120,0,-2120,-4096,-5792,-7094,-7912],np.int64)[abs(i[:,None]-i)]
 block=np.block([[R,C],[C.T,R]])
 assert schur(-block,np.zeros((1,24,24),np.int64),np.zeros((1,24),np.int64),1024).all()
 return coarse[::2],R
def check_batch(table,rows,scale,real=None):
 n=rows.shape[1];factor=1 if real is not None else 2
 if real is None:real=np.zeros((n,n),np.int64)
 for off in range(0,len(rows),160):
  r=rows[off:off+160];im=-skew_matrices(table,r)
  good=proof_batch(real,im,np.full(len(r),int(BUDGET*scale*factor)))
  assert good.all(),r[~good][:3]
CORE_SCALE=P
def verify():
    tables = weight_tables()
    same,allowance = core_blocks(tables[12])
    # Each family check is ordinary 24-anchor Gram arithmetic except for the
    # central parity blocks, which use the certified mixed-block allowance.
    families = [
        (tables[48], [(24,48,2,r,r) for r in range(4)], None, True),
        (tables[24], [(24,24,1,2,2)], None, True),
        (tables[12], [(24,24,1,3,3,2),(24,24,1,4,5,2)], None, False),
        (same, [(12,12,1,r,r) for r in (3,4,5)], allowance, False),
    ]
    for table, runs, real, deduplicate in families:
        seen = set()
        count = 0
        # A short exact signature suffices when many fine profiles give the
        # same matrix. Give equal coefficients the same integer identifier.
        ids = np.unique(table,return_inverse=True)[1].reshape(table.shape)
        ids = ids.astype(np.uint16)
        for args in runs:
            size = args[0]
            i,j = np.triu_indices(size,1)
            for rows in profiles(*args):
                if deduplicate and len(rows):
                    signature = ids[j-i,rows[:,i],rows[:,j]]
                    keep = []
                    for index,keyrow in enumerate(signature):
                        key = keyrow.tobytes()
                        if key not in seen:
                            seen.add(key)
                            keep.append(index)
                    rows = rows[keep]
                if len(rows):
                    check_batch(table,rows,CORE_SCALE if real is not None else P,real)
                    count += len(rows)
        print(f"Checked {count} matrices.",flush=True)
    print(f"Area >= ({RATIO}) * pi^2 = {float(RATIO)*pi*pi:.12f}...")
verify()
