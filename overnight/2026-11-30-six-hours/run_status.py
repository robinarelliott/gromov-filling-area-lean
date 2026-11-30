from pathlib import Path
import json,re,datetime
D=Path(__file__).parent
runs=('nested24','correct48d3','signed48','fine48fast','fine48','fine48quarter','band48','phasefit48v2','fringe48','fringe96','fringe192','correct96','rebased96','signed96','radial96','fine96','fine96deep','physical96','interior96','couple96','extended96','fringe96fine','fringe96wide','band96','level192','level192next','level192deep','level192final','angular384','angular576','angular1152','multifringe96','exacthull96','dualdepth96','blenddepth96','conditional96','nonuniform48d1','nonuniform48d2','nonuniform96d1','dense-native')
def proofs():
    out=[]
    for run in runs:
        for sub in ('','exact','exhaustive','fixedcap','planar','paired','sectors','alternate','fresh-replay','frontload'):
            p=D/run/sub/'verified.json'
            if p.is_file():
                try:d=json.loads(p.read_text());out.append((d['area'],run,sub,d.get('source'),p))
                except (KeyError,ValueError):pass
    return sorted(out,reverse=True)
def last(log):
    p=D/log
    if not p.exists():return ''
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-1200));s=f.read().decode(errors='replace').splitlines()
    return s[-1][:170] if s else ''
if __name__=='__main__':
    print(datetime.datetime.now(),[(round(a,10),r) for a,r,s,_,_ in proofs()[:5]])
    for k in ('judge96.log','fixed96.log','band48.log','fine96.log','level192.log','level192-audit.log'):
        print(k,last(k))
