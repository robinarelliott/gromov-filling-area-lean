"""Independent arithmetic and streaming profile checks for the 96-anchor lift."""
import level96 as f
from level96 import P,D,action,Fraction,pi,np,ctypes,time,json,Path
from nested24 import precise
from fixed24 import put
from concurrent.futures import ThreadPoolExecutor
CHARGE=Fraction(48**2,4*P)
def export(m,x):
    v=f.unpack(x[m.w48:m.end].reshape(len(f.MODES),2,f.T))[:,:,:f.S,:f.S]
    es,u=np.linalg.eigh(v)
    doc=dict(delta=np.rint(P*x[:m.w48]).astype(int).tolist(),
                factors=np.rint(f.H*u*np.sqrt(np.maximum(es,0))[:,:,None,:]).astype(int).tolist(),
                outer=np.rint(P*x[m.end:]).astype(int).tolist())
    factors=np.asarray(doc['factors'],np.int64)
    total=(factors@factors.transpose(0,1,3,2)).sum(1)
    denominator=f.L*f.H**2
    if np.any((P*np.einsum('kd,kab->dab',f.Q[:,1:],total))%denominator==denominator//2):
        doc['symmetric_ties']=True
    return doc
def reconstruct(m,doc):
    fac=np.asarray(doc['factors'],np.int64);du=np.asarray(doc['delta'],np.int64);dx=np.asarray(doc['outer'],np.int64)
    assert du.shape==(m.w48,) and dx.shape==(m.w96,) and max(int(abs(du).max()),int(abs(dx).max()))<2**24
    assert fac.shape==(len(f.MODES),2,f.S,f.S) and int(abs(fac).max())<2**22
    psd=fac@fac.transpose(0,1,3,2);tt=psd.sum(1);dd=psd[:,0]-psd[:,1]
    den=f.L*f.H**2
    assert len(f.MODES)*max(int(abs(f.Q).max()),int(abs(f.C).max()))*max(int(abs(tt).max()),int(abs(dd).max()))*P+den<2**63
    def rounded(v):
        if doc.get('symmetric_ties',False):
            return np.sign(v)*((abs(v)+den//2)//den)
        return (v+den//2)//den
    q=rounded(P*np.einsum('kd,kab->dab',f.Q,tt))
    c=rounded(P*np.einsum('kd,kab->dab',f.C[:,1::2],dd))
    rg=np.zeros((48,f.S+1,f.S+1),np.int64);cg=rg.copy();rg[:,:f.S,:f.S]=q;cg[:,:f.S,:f.S]=c
    for a in range(f.S):rg[0,a,a]+=24
    real=np.ascontiguousarray(rg[:,f.GA[:,None],f.GA]);odd=cg[:,f.GA[:,None],f.GA]
    w=m.parent+np.r_[0,du][m.sl48]
    big=np.zeros((96,96,96),np.int64);big[::2]=w.repeat(2,1).repeat(2,2);big[1::2]=odd.repeat(2,1).repeat(2,2)
    big+=np.r_[0,dx][m.sl96]
    assert max(int(np.abs(u).max()) for u in (w,real,big))<2**25
    return big,w,real
def gram(tab,row,diag,trace):
    w,k=tab;n=len(row);i,j=np.triu_indices(n,1)
    d=np.maximum(0,np.ceil(diag*P)).astype(np.int64)
    pad=(int(trace)-int(d.sum()))//n
    if pad<0:return False
    re=np.zeros((n,n),np.int64);im=re.copy()
    re[i,j]=re[j,i]=-k[j-i,row[i],row[j]];im[i,j]=w[j-i,row[i],row[j]];im[j,i]=-im[i,j]
    re[np.diag_indices(n)]=d+pad-k[0,row,row]
    h=re+1j*im;gap=np.linalg.eigvalsh(h)[0]*.65
    if gap<=0:return False
    scale=16384
    try:l=np.linalg.cholesky(h-gap*np.eye(n))*scale
    except np.linalg.LinAlgError:return False
    a=np.rint(l.real).astype(np.int64);b=np.rint(l.imag).astype(np.int64)
    assert 2*n*max(int(abs(a).max()),int(abs(b).max()))**2<2**63 and int((a*a+b*b).sum(1).max())<2**60
    assert max(int(abs(re).max()),int(abs(im).max()))*scale**2<2**60
    re=scale**2*re-a@a.T-b@b.T;im=scale**2*im-b@a.T+a@b.T
    assert n*(int(abs(re).max())+int(abs(im).max()))<2**62
    return bool(np.all(re.diagonal()>=(abs(re)+abs(im)).sum(1)-abs(re.diagonal())))
def validate(m,doc,cap,strict,prior,workers):
    big,w,k=reconstruct(m,doc);act=action(big)/2
    assert cap>=m.budget+CHARGE
    zero=np.zeros_like(big)
    libs={}
    for name,fnm in [('fastgram96','verify96'),('verify96','verify96'),('verifymixed48','verifymixed48')]:
        lib=ctypes.CDLL(str(D/(name+'.dylib')));fn=getattr(lib,fnm);p=ctypes.c_void_p
        fn.argtypes=([p,p,p] if fnm.startswith('verifymixed') else [p,p])+[ctypes.c_int,ctypes.c_int,ctypes.c_int64,p]
        libs[name]=fn
    for t in (1,0):
        wt=(w,k) if t==1 else (big,zero);ft=tuple(v/P for v in wt)
        hp=m.folder/f'hard{t}.npy';hs=set(map(int,np.load(hp))) if hp.exists() else set()
        def test(rows,budget):
            trace=int(P*(2*(budget-CHARGE) if t else 4*budget))
            ids=np.arange(len(rows))
            seq=[('verifymixed48',8),('verifymixed48',70)] if t else [('fastgram96',2),('fastgram96',12),('verify96',70)]
            for name,sw in seq:
                if not len(ids):break
                rr=np.ascontiguousarray(rows[ids],np.uint8);out=np.empty(len(rr),np.uint8)
                addr=[w.ctypes.data,k.ctypes.data] if t else [big.ctypes.data]
                libs[name](*addr,rr.ctypes.data,len(rr),sw,trace,out.ctypes.data);ids=ids[out==0]
            return ids
        def finish(rr,ids):
            nonlocal cap
            if len(ids) and not strict:
                hs.update(map(int,ids[:100]));tmp=m.folder/f'hard-stage{t}.npy';np.save(tmp,np.array(sorted(hs),int));tmp.replace(hp)
            for row in rr:
                d,_,_=precise(ft,row,.001)
                trace=P*(2*(cap-CHARGE) if t else 4*cap)
                if gram(wt,row,d,trace):continue
                if strict:raise ValueError(('failed',t))
                newcap=Fraction(int(np.ceil(16*(d.sum()/(2 if t else 4)+.17))),16)+(CHARGE if t else 0)
                cap=max(cap,newcap)
                while not gram(wt,row,d,P*(2*(cap-CHARGE) if t else 4*cap)):cap+=1
                if prior and act/cap<=prior:return False
            return True
        if not strict:
            rng=np.random.default_rng(689511+t)
            ids=np.unique(np.r_[list(sorted(hs)),*[m.starts[t][h]+rng.integers(len(z),size=min(24000,len(z))) for h,z in enumerate(m.pools[t])]]).astype(int)
            rr=m.extract(t,ids);left=test(rr,cap)
            if not finish(rr[left],ids[left]):return
        with ThreadPoolExecutor(max_workers=workers) as th:
            for h,pool in enumerate(m.pools[t]):
                chunk=12000;batch=workers*chunk
                for start in range(0,len(pool),batch):
                    parts=[(a,pool[a:min(len(pool),a+chunk)]) for a in range(start,min(len(pool),start+batch),chunk)]
                    jobs=[th.submit(test,r,cap) for _,r in parts]
                    for (a,r),job in zip(parts,jobs):
                        pending=job.result()
                        if not finish(r[pending],m.starts[t][h]+a+pending):return
                    if start%(batch*70)==0 or start+batch>=len(pool):
                        print('shell progress',t,h,min(len(pool),start+batch),len(pool),'current',float(act/cap)*pi*pi,flush=True)
                    if not strict and time.time()>=1796045240:return
    return act/cap,cap
def main():
    o=f.options();m=f.Model(o);f.verify_modes();dest=m.folder/'verified.json';tried=set()
    if o.verify:
        doc=json.loads(o.verify.read_text());ratio,cap=validate(m,doc,Fraction(doc['budget']),True,None,3)
        assert str(ratio)==doc['ratio'];print('Complete 96-pair replay',ratio,float(ratio)*pi*pi,flush=True);return
    while time.time()<1796045240 and not (m.folder/'stop').exists():
        rec=[]
        for path in m.folder.glob('scan-*.npz'):
            if path in tried:continue
            try:
                with np.load(path) as z:rec.append((float(z['estimate']),path))
            except (ValueError,OSError):pass
        if not rec:time.sleep(20);continue
        score,path=max(rec)
        prior=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else action(m.parent)/m.budget
        if score<float(prior)*pi*pi+.003:time.sleep(20);continue
        tried.add(path);z=np.load(path);doc=export(m,z['x'])
        cap=max(m.budget+CHARGE,Fraction(int(np.ceil(8*(float(z['high'])+.4))),8))
        print('Testing',path.name,score,flush=True)
        ans=validate(m,doc,cap,False,prior,3)
        if ans:
            ratio,b=ans
            if ratio>prior:
                doc.update(ratio=str(ratio),budget=str(b),area=float(ratio)*pi*pi,source=path.name,profiles=[int(v[-1]) for v in m.starts])
                put(m.folder/('proof-'+path.stem+'.json'),doc);put(dest,doc)
                print('Verified 96-pair bound',doc['area'],flush=True)
if __name__=='__main__':main()
