"""Screen 96-anchor mixtures independently, then stream exact Gram/Schur witnesses."""
import argparse,ctypes,hashlib,json,time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from math import pi
from pathlib import Path
import numpy as np
import level96 as base
import replay96 as old
from fixed24 import D,P,action,put
from nested24 import precise
from structure_check import physical,mixed
def tables(m,doc):
    b,w,k=old.reconstruct(m,doc);physical(b);physical(w);mixed(k)
    e=getattr(m,"interior_depth",2)+1
    inherited=m.inherited_table(doc) if hasattr(m,'inherited_table') else m.parent
    change=(w-inherited)[:,e:-e,e:-e]
    if hasattr(m,'enumerated_inner_support'):
        assert not change[~m.enumerated_inner_support[:,e:-e,e:-e]].any()
    else:assert not change.any()
    assert not k[:,e:-e,e:-e].any()
    if getattr(m,'radial_projection',len(m.pools[0])==4):
        s=np.arange(3,93);p=np.where(np.minimum(s,95-s)<=3,s,2*(s//2))
        assert np.array_equal(b[:,s[:,None],s],b[:,p[:,None],p])
    return b,w,k
def screening(m,tried):
    ss=[]
    for p in m.folder.glob('scan-*.npz'):
        if p.name in tried:continue
        try:
            with np.load(p) as z:ss.append((float(z['estimate']),p))
        except (OSError,ValueError):pass
    if not ss:return
    ss=sorted(ss,reverse=True);mix=[v for v in ss if int(v[1].stem.split('-')[-1])>=60000]
    fixed=[z for z in ss if int(z[1].stem.split('-')[-1])>=80000];trans=[z for z in ss if 35000<=int(z[1].stem.split('-')[-1])<40000]
    shortlist=list(dict.fromkeys(ss[:4]+mix[:3]+fixed[:2]+trans[:1]))
    rng=np.random.default_rng(780152);ids=[]
    for t in (0,1):
        aa=[np.arange(min(200,int(m.starts[t][-1])))]
        for p in (m.folder/f'hard{t}.npy',m.folder/f'stress-latest{t}.npy',m.folder/'exact'/f'difficult{t}.npy'):
            if p.exists():aa.append(np.load(p))
        for h,size in enumerate(np.diff(m.starts[t])):aa.append(m.starts[t][h]+rng.integers(size,size=min(9500,size)))
        ids.append(np.unique(np.concatenate(aa)))
    results=[]
    for _,p in shortlist:
        with np.load(p) as z:doc=old.export(m,z['x'])
        b,w,k=tables(m,doc);tabs=(b/P,w/P,k/P);high=float(m.budget)+float(old.CHARGE)
        for t in (0,1):
            rr=m.extract(t,ids[t]);v=m.scan(t,tabs,rr,11,False)[0];ix=np.argsort(v)[-65:];u=m.scan(t,tabs,rr[ix],90,False)[0];h=ix[np.argsort(u)[-9:]]
            tt=(tabs[0],np.zeros_like(tabs[0])) if not t else tabs[1:]
            high=max(high,max(precise(tt,r,.002)[0].sum()/(2 if t else 4)+(float(old.CHARGE) if t else 0) for r in rr[h]))
        results.append((float(action(b)/2)*pi*pi/high,p,high,doc))
    return max(results,key=lambda z:z[0])
def replay(m,doc,estimate,prior,workers,storage,strict=False):
    b,w,k=tables(m,doc);act=action(b)/2;floor=m.budget+old.CHARGE
    cap=Fraction(doc['budget']) if strict else max(floor,Fraction(int(np.ceil(8*(estimate+.3))),8))
    assert cap>=floor
    key=hashlib.sha256(json.dumps({v:doc[v] for v in ('delta','factors','outer','blend','symmetric_ties') if v in doc},sort_keys=True).encode()).hexdigest()[:20]
    save=storage/f'progress-{key}.json';state=json.loads(save.read_text()) if save.exists() and not strict else dict(level=0,shell=0,offset=0,cap=str(cap))
    cap=Fraction(state['cap']);libs={}
    if not strict and act/cap<=prior:return
    for name,raw in [('sparsegram96','verify96'),('sparseneighbor96','verify96'),('strictgroup96','verify96'),('sparseneighbor48','verify48'),('fastgram48','verify48'),('verify48','verify48'),('gram96_2048_192','verify96'),('gram96_4096_160','verify96'),('verify96','verify96'),('sparsemixed48','verifymixed48'),('fastmixed48','verifymixed48'),('verifymixed48','verifymixed48')]:
        fn=getattr(ctypes.CDLL(str(D/(name+'.dylib'))),raw);p=ctypes.c_void_p
        fn.argtypes=([p,p,p] if raw.startswith('verifymixed') else [p,p])+[ctypes.c_int,ctypes.c_int,ctypes.c_int64,p];libs[name]=fn
    paired=bool(doc.get('paired_check'));paired_work=0;last_prune=0.
    sector=doc.get('sector_check',False);sector_work=0
    records=doc.setdefault('phase_trees',{}) if sector else {};recordpath=storage/f'sectors-{key}.json'
    if sector and recordpath.exists() and not strict:records.update(json.loads(recordpath.read_text()))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for level in range(state['level'],2):
            t=1-level;wt=(w,k) if t else (b,np.zeros_like(b));tf=tuple(v/P for v in wt);addr=[v.ctypes.data for v in wt] if t else [b.ctypes.data]
            hp=storage/f'difficult{t}.npy';hs=set(np.load(hp)) if hp.exists() else set()
            seq=((('fastmixed48' if strict else 'sparsemixed48'),3),('fastmixed48',15),('verifymixed48',60)) if t else ((('gram96_2048_192' if strict else 'sparsegram96'),3),('gram96_4096_160',15),('verify96',65))
            def trace(bound):return int(2*P*(bound-old.CHARGE) if t else 4*P*bound)
            def check(rr,budget):
                left=np.arange(len(rr))
                for name,sw in seq:
                    if not len(left):break
                    r=rr if len(rr)==len(left) else np.ascontiguousarray(rr[left]);out=np.empty(len(r),np.uint8)
                    libs[name](*addr,r.ctypes.data,len(r),sw,trace(budget),out.ctypes.data);left=left[out==0]
                return left
            ordinary48=t and not k[:,3:-3,3:-3].any()
            hstart=state['shell'] if level==state['level'] else 0
            order=list(range(len(m.pools[t])))
            if not t and getattr(m,'frontload',False) and len(order)>3:order=[0,1,*order[3:],2]
            for position in range(hstart,len(order)):
                h=order[position]
                if t and h>=2 and ordinary48 and not strict:
                    seq=(('sparseneighbor48',3),('fastgram48',16),('verify48',65));addr=[w.ctypes.data]
                pool=m.pools[t][h];off=state['offset'] if level==state['level'] and position==hstart else 0;chunk=12000
                while off<len(pool):
                    if not strict and time.time()-last_prune>45:
                        from run_status import proofs
                        latest=proofs();last_prune=time.time()
                        if latest:
                            prior=max(prior,Fraction(json.loads(latest[0][-1].read_text())['ratio']))
                            if act/cap<=prior:return
                    if not t and strict and h>=2:
                        first='strictgroup96' if h>2 or off>len(pool)//10 else 'gram96_2048_192'
                        seq=((first,3),('gram96_4096_160',15),('verify96',65))
                    if not t and not strict:
                        first="sparseneighbor96" if h>2 or (h==2 and off>len(pool)//3) else "sparsegram96"
                        seq=((first,3),("gram96_4096_160",15),("verify96",65))
                    jobs=[];initial=cap
                    for s in range(off,min(len(pool),off+chunk*workers),chunk):
                        r=np.ascontiguousarray(pool[s:s+chunk])
                        if t and h>=2 and ordinary48:assert r.min()>=3 and r.max()<45
                        jobs.append((s,r,ex.submit(check,r,cap)))
                    for s,rr,job in jobs:
                        left=job.result()
                        if cap>initial and len(left):left=left[check(np.ascontiguousarray(rr[left]),cap)]
                        if len(left) and not strict:
                            hs.update(m.starts[t][h]+s+left[:100]);tmp=storage/f'located{t}.npy';np.save(tmp,np.array(sorted(hs),int));tmp.replace(hp)
                        for j in left:
                            r=rr[j];dg=precise(tf,r,.001)[0]
                            if old.gram(wt,r,dg,trace(cap)):continue
                            if sector:
                                from sectors96 import cover_profile
                                name=str(t)+'-'+r.tobytes().hex();existing=records.get(name)
                                if existing or (not strict and sector_work<90):
                                    if not existing:sector_work+=1
                                    tree=cover_profile(wt,r,(cap-old.CHARGE if t else 2*cap),existing,strict)
                                    if tree:
                                        if not existing:
                                            records[name]=tree;put(recordpath,records)
                                            print('Exact scalar phase tree',t,h,s+j,'nodes',tree['nodes'],flush=True)
                                        continue
                            if t and paired:
                                import pair_full
                                completion_count=pair_full.count(r,3)
                                if completion_count>850000 and doc.get("companion_check"):
                                    import companion_check as partners
                                    choice=partners.check(b,w,k,r,dg,cap)
                                    if choice:
                                        print("Conditional parity check",h,s+j,"partner and direct counts",choice,flush=True);continue
                                if completion_count<=850000 and (strict or paired_work+completion_count<=5000000):
                                    paired_work+=completion_count
                                    if pair_full.check(b,r,cap,850000,min(workers,4)):
                                        print('Replaced parity row',h,s+j,'by',completion_count,'complete 96-words',flush=True);continue
                            if strict:raise ValueError(('failed',t,h,s+j))
                            cap=max(cap,Fraction(int(np.ceil(16*(dg.sum()/(2 if t else 4)+.16))),16)+(old.CHARGE if t else 0))
                            while not old.gram(wt,r,dg,trace(cap)):cap+=1
                            if act/cap<=prior:return
                    off=min(len(pool),off+chunk*workers)
                    if not strict:put(save,dict(level=level,shell=position,offset=off,cap=str(cap)))
                    if off==len(pool) or off%(chunk*workers*45)==0:print('stream',t,h,off,len(pool),'area',float(act/cap)*pi*pi,flush=True)
                    if not strict and time.time()>=1796045240:return
    return act/cap,cap
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='correct96');ap.add_argument('--radial',action='store_true');ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--paired',action='store_true');ap.add_argument('--sectors',action='store_true');ap.add_argument('--independent-stream',action='store_true');ap.add_argument('--frontload',action='store_true');ap.add_argument('--resume-scan');ap.add_argument('--verify',type=Path);ap.add_argument('--threshold',type=float,default=6.115);o=ap.parse_args()
    if o.radial:
        from radial96 import Radial
        m=Radial(o)
    else:m=base.Model(o)
    m.frontload=o.frontload
    storage=m.folder/('frontload' if o.frontload else 'alternate' if o.independent_stream else 'sectors' if o.sectors else 'paired' if o.paired else 'exact');storage.mkdir(exist_ok=True);base.verify_modes();dest=storage/'verified.json'
    if o.verify:
        doc=json.loads(o.verify.read_text());r=replay(m,doc,0,None,o.workers,storage,True)
        assert str(r[0])==doc['ratio'];print('Strict full 96-pair replay',r[0],float(r[0])*pi*pi,flush=True);return
    last_rejected=None
    done=storage/'tried.json';tried=set(json.loads(done.read_text())) if done.exists() else set()
    while time.time()<1796045240 and not (storage/'stop').exists():
        signature=(len(list(m.folder.glob('scan-*.npz'))),len(tried))
        if not o.resume_scan and signature==last_rejected:time.sleep(25);continue
        if o.resume_scan:
            pp=m.folder/o.resume_scan;o.resume_scan=None
            with np.load(pp) as z:cc=(float(z["estimate"]),pp,float(z["high"]),old.export(m,z["x"]))
        else:cc=screening(m,tried)
        if not cc:time.sleep(30);continue
        score,p,h,doc=cc
        if o.paired:doc['paired_check']=True;doc['companion_check']=True
        if o.sectors:doc['sector_check']=True
        prior=Fraction(json.loads(dest.read_text())['ratio']) if dest.exists() else action(m.parent)/m.budget
        from run_status import proofs as recorded
        best=recorded()
        if best:prior=max(prior,Fraction(json.loads(best[0][-1].read_text())['ratio']))
        if o.paired and (m.folder/'exact'/'verified.json').exists():prior=max(prior,Fraction(json.loads((m.folder/'exact'/'verified.json').read_text())['ratio']))
        if score<max(o.threshold,float(prior)*pi*pi+.001):last_rejected=signature;time.sleep(25);continue
        print('Fresh 96 scan',p.name,'screen',score,'cap',h,flush=True)
        result=replay(m,doc,h,prior,o.workers,storage)
        tried.add(p.name);put(done,sorted(tried))
        if result:
            r,b=result
            if r>prior:
                doc.update(ratio=str(r),budget=str(b),area=float(r)*pi*pi,source=p.name,profiles=[int(v[-1]) for v in m.starts])
                put(storage/('proof-'+p.stem+'.json'),doc);put(dest,doc);print('Exact 96-pair certificate',doc['area'],flush=True)
if __name__=='__main__':main()
