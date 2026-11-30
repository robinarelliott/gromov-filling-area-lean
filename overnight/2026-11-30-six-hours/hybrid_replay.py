from hybrid48 import *
from fourier_replay import exported,reconstruct,raw_check,integer_gram
from doubling import integer_witness,matrix
from concurrent.futures import ThreadPoolExecutor
ROUND_CHARGE=Fraction(24**2,4*P)
def make(m,doc):
    w,k,_=reconstruct(doc);fac=np.asarray(doc['factors'],np.int64)
    psd=fac@fac.transpose(0,1,3,2)
    diff=np.zeros((len(f.MODES),f.S+1,f.S+1),np.int64);diff[:,:f.S,:f.S]=psd[:,0]-psd[:,1]
    den=f.L*1024**2;num=np.einsum('kd,kab->dab',f.C[:,1::2],diff)
    assert int(abs(num).max())*P+den<2**63
    odd=(P*num+den//2)//den
    big=np.zeros((48,48,48),np.int64);big[::2]=w;big[1::2]=odd[:,f.G[:,None],f.G]
    extra=np.asarray(doc['outer'],np.int64)
    assert extra.shape==(m.outer.slot.max(),) and abs(extra).max()<2**24
    big+=np.r_[0,extra][m.outer.slot]
    assert int(abs(big).max())<2**25
    return w,k,big
def validate(m,doc,cap,strict,prior=None):
    w,k,big=make(m,doc)
    assert cap>=9789+ROUND_CHARGE
    act=action(big)/2
    hards=[]
    for t in (0,1):
        p=m.folder/f'hard{t}.npy'
        hards.append(set(map(int,np.load(p))) if p.exists() else set())
    def add(t,ids):
        if strict:return
        hards[t].update(map(int,ids))
        tmp=m.folder/f'tmp{t}.npy';np.save(tmp,np.array(sorted(hards[t]),int));tmp.replace(m.folder/f'hard{t}.npy')
    left=raw_check(w,k,m.deep,cap-ROUND_CHARGE)
    if len(left) and not strict:add(1,left[:300])
    if len(left)>40000 and not strict:return
    for j in left:
        r=m.deep[j];d,_,_=precise((w/P,k/P),r,.001)
        if integer_gram(w,k,r,d,cap-ROUND_CHARGE):continue
        if strict:raise ValueError(('inner',j))
        cap=max(cap,Fraction(int(np.ceil(16*(d.sum()/2+.12))),16)+ROUND_CHARGE)
        while not integer_gram(w,k,r,d,cap-ROUND_CHARGE):cap+=1
        if prior and act/cap<=prior:return
    lib=ctypes.CDLL(str(D/'verify48.dylib'));p=ctypes.c_void_p
    fn=lib.verify48;fn.argtypes=[p,p,ctypes.c_int,ctypes.c_int,ctypes.c_int64,p]
    def test(r,cp):
        left=np.arange(len(r))
        for sweep in (11,70):
            if not len(left):break
            local=np.ascontiguousarray(r[left],np.uint8);out=np.empty(len(left),np.uint8)
            fn(big.ctypes.data,local.ctypes.data,len(left),sweep,int(4*P*cp),out.ctypes.data)
            left=left[out==0]
        return left
    tab=(big/P,np.zeros_like(big))
    def finish(rr,ids):
        nonlocal cap
        if len(ids):add(0,ids[:100])
        for r,j in zip(rr,ids):
            mat=matrix(big,r);d,_,_=precise(tab,r,.001)
            if integer_witness(mat,d,2*cap):continue
            if strict:raise ValueError(('outer',j))
            cap=max(cap,Fraction(int(np.ceil(16*(d.sum()/4+.12))),16))
            while not integer_witness(mat,d,2*cap):cap+=1
            if prior and act/cap<=prior:return False
        return True
    if not strict:
        rng=np.random.default_rng(791)
        ids=np.unique(np.r_[list(sorted(hards[0])),*[m.outer.starts[h]+rng.choice(len(a),min(9000,len(a)),replace=False) for h,a in enumerate(m.outer.pool)]]).astype(int)
        r=m.outer.extract(ids);left=test(r,cap)
        if not finish(r[left],ids[left]):return
    with ThreadPoolExecutor(max_workers=2) as threads:
        for h,pool in enumerate(m.outer.pool):
            for off in range(0,len(pool),60000):
                parts=[(s,pool[s:min(off+60000,len(pool),s+30000)]) for s in range(off,min(len(pool),off+60000),30000)]
                jobs=[threads.submit(test,rr,cap) for _,rr in parts]
                for (s,rr),job in zip(parts,jobs):
                    left=job.result()
                    if not finish(rr[left],m.outer.starts[h]+s+left):return
    return act/cap,cap
def main():
    opt=options();m=Model(opt);dest=m.folder/'verified.json';f.verify_modes()
    if opt.verify:
        doc=json.loads(opt.verify.read_text());assert doc['depth']==opt.depth
        ratio,cap=validate(m,doc,Fraction(doc['budget']),True)
        assert str(ratio)==doc['ratio']
        print('Replayed hybrid certificate',ratio,float(ratio)*pi*pi,flush=True);return
    tried=set()
    while time.time()<1796045240 and not (m.folder/'stop').exists():
        rec=[]
        for path in m.folder.glob('scan-*.npz'):
            if path not in tried:
                try:
                    with np.load(path) as z:rec.append((float(z['estimate']),path))
                except (ValueError,OSError):pass
        if not rec:time.sleep(15);continue
        score,path=max(rec);tried.add(path)
        old=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else Fraction('591822619/962297856')
        if score<float(old)*pi*pi+.00045:continue
        z=np.load(path);x=z['x'];doc=exported(x[:m.oldn])
        doc['outer']=np.rint(P*x[m.oldn:]).astype(int).tolist();doc['depth']=opt.depth
        cap=max(Fraction(9789)+ROUND_CHARGE,Fraction(int(np.ceil(8*(float(z['high'])+.3))),8))
        print('Testing',path.name,score,flush=True)
        result=validate(m,doc,cap,False,old)
        if result:
            ratio,cap=result
            if ratio>old:
                doc.update(ratio=str(ratio),area=float(ratio)*pi*pi,budget=str(cap),source=path.name,
                           outer_profiles=int(m.outer.starts[-1]),inner_profiles=len(m.deep))
                put(m.folder/('proof-'+path.stem+'.json'),doc);put(dest,doc)
                print('Verified',doc['area'],flush=True)
if __name__=='__main__':main()
