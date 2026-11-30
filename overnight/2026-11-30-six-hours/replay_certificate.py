"""Replay a frozen certificate and its exact ancestors from the six-hour search."""
import argparse,hashlib,json,os,subprocess,sys,tempfile
from fractions import Fraction
from pathlib import Path
D=Path(__file__).resolve().parent
def run(args):
    print('Replaying',' '.join(map(str,args)),flush=True)
    subprocess.run([sys.executable,'-B','-u',*map(str,args)],cwd=D,check=True,
                   env={**os.environ,'OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1'})
def replay(family,path,workers,tmp,done,ancestors=True):
    folder=D/family;doc=json.loads(path.read_text());key=(family,hashlib.sha256(json.dumps(doc,sort_keys=True).encode()).hexdigest())
    if key in done:return
    def parent(name,src):
        if not ancestors:return
        if isinstance(src,dict):
            d=hashlib.sha256(json.dumps(src,sort_keys=True).encode()).hexdigest()[:20];p=tmp/(name+'-'+d+'.json');p.write_text(json.dumps(src));src=p
        replay(name,Path(src),workers,tmp,done,True)
    def embedded():
        z=json.loads((folder/'parent.json').read_text());parent(z['run'],z['proof'])
    w=['--workers',str(workers)]
    if family=='nested24':args=['nested_replay.py']
    elif family in ('correct48d3','signed48'):
        parent('nested24',folder/'parent24.json')
        args=[('strong_audit.py' if family=='correct48d3' else 'signed48.py'),'--output',family,*w]
    elif family in ('fine48','fine48fast','fine48quarter','band48','phasefit48','phasefit48v2'):
        parent('correct48d3',folder/'parent48.json')
        if family=='fine48quarter':parent('fine48fast',folder/'parent-fine.json')
        ordinary='bandgrid.py' if 'unitdepth' in doc else 'fine48.py'
        args=['planar_fine.py' if doc.get('planar') is not None else ordinary,'--output',family,'--depth',str(doc['depth']),'--q',str(doc['q']),*w]
        if 'unitdepth' in doc:args+=['--unitdepth',str(doc['unitdepth'])]
        elif doc.get('planar') is not None:args+=['--simple']
        if family=='fine48quarter':args+=['--parentfine',str(folder/'parent-fine.json')]
    elif family in ('correct96','rebased96','radial96','signed96','physical96','interior96','couple96','extended96','exacthull96','dualdepth96','blenddepth96','conditional96'):
        if family=='physical96':
            z=json.loads((folder/'fine-parent.json').read_text());parent(z['family'],z['proof'])
        else:parent('correct48d3',folder/'parent48.json')
        args=[family+'.py' if family in ('physical96','signed96','interior96','extended96','dualdepth96','blenddepth96','conditional96') else 'judge96.py','--output',family,*w]
        if family=='radial96':args.append('--radial')
        if family=='blenddepth96':parent('correct48d3',folder/'parent-strong.json')
    elif family in ('fine96','fine96deep'):
        embedded();args=['fine96.py','--output',family,'--depth',str(doc['depth']),*w]
    elif family.startswith('nonuniform'):
        z=json.loads((folder/'parent.json').read_text());parent(z['family'],z['proof'])
        run(['shifted_coverage.py',str(doc['n']),doc['grid']])
        args=['shifted_fit.py','--n',str(doc['n']),'--depth',str(doc['depth']),'--output',family,*w]
    elif family=='multifringe96':
        z=json.loads((D/'fringe96wide'/'parent.json').read_text());parent(z['family'],z['proof'])
        args=['multifringe96.py',*w]
    elif family.startswith('fringe'):
        z=json.loads((folder/'parent.json').read_text());parent(z['family'],z['proof'])
        args=['fringe_fit.py','--output',family,'--n',str(doc['n']),'--q',str(doc['q']),'--limit',str(doc['limit']),*w]
    elif family.startswith('level192'):
        embedded();args=['deep192.py' if family=='level192deep' else 'level192.py','--output',family,*w]
    elif family.startswith('angular'):
        embedded();args=['dense96.py','--output',family,'--anchors',str(doc['anchors']),'--depth',str(doc.get('depth',1)),*w]
    else:raise ValueError('Unrecognised certificate family '+family)
    run(args+['--verify',str(path.resolve())]);done.add(key)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('family',nargs='?');p.add_argument('certificate',type=Path,nargs='?')
    p.add_argument('--workers',type=int,default=4);p.add_argument('--only-this-level',action='store_true');p.add_argument('--baseline',action='store_true')
    o=p.parse_args()
    if o.baseline:run(['baseline.py','--parents'])
    if o.family and o.certificate:family=o.family;path=o.certificate
    elif not o.family and not o.certificate:
        m=json.loads((D/'RESULT.json').read_text());family=m['family'];path=D/m['certificate']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==m['sha256']
    else:p.error('Supply both the family and the certificate, or omit both.')
    with tempfile.TemporaryDirectory() as temp:replay(family,path,o.workers,Path(temp),set(),not o.only_this_level)
if __name__=='__main__':main()
