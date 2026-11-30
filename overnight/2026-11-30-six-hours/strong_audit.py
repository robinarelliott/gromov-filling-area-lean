"""Chunked exact verification of large 48-pair outer shells, with independent screening."""
from strong48 import *
from fourier_replay import raw_check,integer_gram
from nested24 import precise
from doubling import matrix,integer_witness
from concurrent.futures import ThreadPoolExecutor
import hashlib
def choose(m,options,tried):
    sources=[]
    for p in m.folder.glob('scan-*.npz'):
        if p.name in tried or (m.opt.depth==4 and int(p.stem.split("-")[-1])<48):continue
        try:
            with np.load(p) as z:sources.append((float(z['estimate']),p))
        except (OSError,ValueError):pass
    if not sources:return
    scores=[]
    rng=np.random.default_rng(883971)
    test=[np.arange(min(9300,int(m.outer.starts[-1])))]
    for h,p in enumerate(m.outer.pool):
        test.append(m.outer.starts[h]+rng.choice(len(p),min(70000,len(p)),replace=False))
    for p in (m.folder/'hard0.npy',m.folder/'audit48-rows.npy',options/'difficult.npy'):
        if p.exists():test.append(np.load(p))
    test=np.unique(np.concatenate(test))
    for _,path in sorted(sources,reverse=True)[:4]:
        with np.load(path) as z:x=z['x']
        doc=export(m,x);w,k,big=make(m,doc);top=[]
        for off in range(0,len(test),35000):
            ids=test[off:off+35000];v=m.outer.scan(big,ids,14,False)[0]
            high=np.argsort(v)[-35:];top.extend(zip(v[high],ids[high]))
        ids=np.asarray([i for _,i in sorted(top,reverse=True)[:70]],int)
        v=m.outer.scan(big,ids,110,True)[0];hot=ids[np.argsort(v)[-20:]]
        tab=(big/P,np.zeros_like(big))
        norms=[precise(tab,r,.002)[0].sum()/4 for r in m.outer.extract(hot)]
        h=max(float(m.parent_budget)+.1,max(norms),float(v.max())/2)
        estimate=float(action(big)/2)*pi*pi/h
        scores.append((estimate,path,h,doc))
    return max(scores,key=lambda e:e[0])
def audit(m,doc,h,storage,source,prior,workers,strict=False):
    w,k,big=make(m,doc);act=action(big)/2
    floor=m.parent_budget+hybrid_replay.ROUND_CHARGE
    cap=max(floor,Fraction(int(np.ceil(8*(h+.25))),8)) if not strict else Fraction(doc['budget'])
    assert cap>=floor
    key=hashlib.sha256(json.dumps({s:doc[s] for s in ('delta','factors','outer')},sort_keys=True).encode()).hexdigest()[:20]
    stage=storage/f'check-{key}.json'
    if stage.exists() and not strict:
        state=json.loads(stage.read_text());cap=Fraction(state['budget'])
    else:state=dict(shell=-1,offset=0,budget=str(cap))
    hardfile=storage/'difficult.npy'
    hardest=set(map(int,np.load(hardfile))) if hardfile.exists() else set()
    def savehard(ids):
        if not len(ids) or strict:return
        hardest.update(map(int,ids))
        tmp=storage/'hard-stage.npy';np.save(tmp,np.array(sorted(hardest),int));tmp.replace(hardfile)
    if state['shell']==-1:
        rem=raw_check(w,k,m.deep,cap-hybrid_replay.ROUND_CHARGE)
        tf=(w/P,k/P)
        for j in rem:
            r=m.deep[j];d,_,_=precise(tf,r,.001)
            if integer_gram(w,k,r,d,cap-hybrid_replay.ROUND_CHARGE):continue
            if strict:raise ValueError(('failed inner',j))
            cap=max(cap,Fraction(int(np.ceil(16*(d.sum()/2+.14))),16)+hybrid_replay.ROUND_CHARGE)
            while not integer_gram(w,k,r,d,cap-hybrid_replay.ROUND_CHARGE):cap+=1
            if act/cap<=prior:return
        state.update(shell=0,offset=0,budget=str(cap))
        if not strict:put(stage,state)
    fns=[]
    for file in getattr(m,'verify_files',('fastgram48.dylib','verify48.dylib')):
        lib=ctypes.CDLL(str(D/file));fn=getattr(lib,getattr(m,"verify_name","verify48"));p=ctypes.c_void_p
        fn.argtypes=[p,p,ctypes.c_int,ctypes.c_int,ctypes.c_int64,p];fns.append(fn)
    def checkpool(pool,start,step,budget):
        rr=np.ascontiguousarray(pool[start:min(start+step,len(pool))],np.uint8)
        ids=np.arange(len(rr))
        for fn,sweeps in ((fns[0],2),(fns[0],12),(fns[1],80)):
            if not len(ids):break
            row=rr if len(ids)==len(rr) else np.ascontiguousarray(rr[ids])
            flags=np.empty(len(row),np.uint8)
            fn(big.ctypes.data,row.ctypes.data,len(row),sweeps,int(4*P*budget),flags.ctypes.data)
            ids=ids[flags==0]
        return rr[ids],ids+start
    tf=(big/P,np.zeros_like(big));step=35000
    with ThreadPoolExecutor(max_workers=workers) as threads:
        for hh in range(state['shell'],len(m.outer.pool)):
            pool=m.outer.pool[hh];off=state['offset'] if hh==state['shell'] else 0
            while off<len(pool):
                jobs=[threads.submit(checkpool,pool,start,step,cap) for start in range(off,min(len(pool),off+workers*step),step)]
                for job in jobs:
                    rr,ids=job.result()
                    if len(ids):savehard(ids[:60]+m.outer.starts[hh])
                    for r,idx in zip(rr,ids):
                        d,_,_=precise(tf,r,.001);mat=matrix(big,r)
                        if integer_witness(mat,d,2*cap):continue
                        if strict:raise ValueError(('failed outer',hh,idx))
                        cap=max(cap,Fraction(int(np.ceil(16*(d.sum()/4+.15))),16))
                        while not integer_witness(mat,d,2*cap):cap+=1
                        if act/cap<=prior:
                            print('separated',source,'by shell',hh,'row',idx,'cap',cap,flush=True);return
                off=min(len(pool),off+workers*step)
                if not strict:put(stage,dict(shell=hh,offset=off,budget=str(cap)))
                if off%(workers*step*15)==0 or off==len(pool):
                    print('checked',source,hh,off,'/',len(pool),'current area',float(act/cap)*pi*pi,flush=True)
                if not strict and time.time()>=1796045240:return
            state=dict(shell=hh+1,offset=0,budget=str(cap))
            if not strict:put(stage,state)
    return act/cap,cap
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='strong48d3');ap.add_argument('--depth',type=int,default=3)
    ap.add_argument('--workers',type=int,default=3);ap.add_argument('--verify',type=Path)
    o=ap.parse_args()
    if o.depth==4:
        from deep48 import Deep
        m=Deep(o)
    else:m=Strong(o)
    storage=m.folder/'exhaustive';storage.mkdir(exist_ok=True);old.verify_modes()
    if o.verify:
        doc=json.loads(o.verify.read_text())
        result=audit(m,doc,0,storage,o.verify.name,None,o.workers,True)
        assert str(result[0])==doc['ratio'];print('Independent exact replay',result,float(result[0])*pi*pi,flush=True);return
    done=storage/'tested.json';tried=set(json.loads(done.read_text())) if done.exists() else set()
    dest=storage/'verified.json'
    while time.time()<1796045240 and not (storage/'stop').exists():
        choice=choose(m,storage,tried)
        if not choice:time.sleep(30);continue
        score,p,h,doc=choice
        prior=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else action(m.inner.frozen)/m.parent_budget
        if score<max(6.101 if o.depth==3 else 6.117,float(prior)*pi*pi+.0006):
            time.sleep(30);continue
        print('new full check',p.name,'external estimate',score,'budget estimate',h,flush=True)
        result=audit(m,doc,h,storage,p.name,prior,o.workers)
        tried.add(p.name);put(done,sorted(tried))
        if result:
            ratio,cap=result
            if ratio>prior:
                doc.update(ratio=str(ratio),area=float(ratio)*pi*pi,budget=str(cap),source=p.name,outer_profiles=int(m.outer.starts[-1]),inner_profiles=len(m.deep))
                put(storage/('proof-'+p.stem+'.json'),doc);put(dest,doc)
                print('Complete exact certificate',doc['area'],flush=True)
if __name__=='__main__':main()
