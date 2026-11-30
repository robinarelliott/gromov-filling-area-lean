"""Build the native verifiers and regenerate the exhaustive word lists used by the winning certificate."""
import argparse,os,shutil,subprocess,sys,tempfile
from pathlib import Path
D=Path(__file__).resolve().parent
def command(*args):
    print(' '.join(map(str,args)),flush=True);subprocess.run(list(map(str,args)),cwd=D,check=True)
def native(name,shared=False):
    src=D/(name+'.cpp');target=D/(name+('.dylib' if shared else ''))
    if not target.exists():
        compiler=os.getenv('CXX') or shutil.which('clang++') or 'c++'
        args=[compiler,'-O3','-std=c++17']
        if shared:args+=(['-dynamiclib'] if sys.platform=='darwin' else ['-shared','-fPIC'])
        command(*args,src,'-o',target)
    return target
def generated(dst,cmd):
    if dst.exists():return
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        stage=Path(tmp)/'fresh.bin';command(*cmd,stage);stage.replace(dst)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit-lists',action='store_true',help='Check all canonical lists against independent dynamic-programming counts.')
    p.add_argument('--family',default='correct96');o=p.parse_args()
    import json
    if (D/'RESULT.json').exists() and '--family' not in sys.argv:o.family=json.loads((D/'RESULT.json').read_text())['family']
    for name in ['mixed12','mixed24','mixed48','phase48','phase96','verifymixed','verifymixed12','verifymixed48','fastmixed48','sparsemixed48','fastgram48','verify48','gram96_2048_192','gram96_4096_160','sparseneighbor48','sparsegram96','sparseneighbor96','strictgroup96','verify96','parity_words','companions']:
        native(name,True)
    families=set()
    def visit(name):
        if name in families:return
        families.add(name)
        if name=='multifringe96':visit('fringe96wide');visit('fringe96fine')
        for path in (D/name).glob('*parent*.json'):
            meta=json.loads(path.read_text())
            if path.name in ('parent.json','fine-parent.json'):visit(meta.get('run') or meta['family'])
            elif path.name in ('parent48.json','parent-strong.json'):visit('correct48d3')
            elif path.name=='parent24.json':visit('nested24')
    visit(o.family)
    additional=[]
    if families.intersection(('extended96','dualdepth96','blenddepth96','conditional96','multifringe96','level192deep')) or any(f.startswith('fringe') for f in families):native('fringe_words');native('fringe_audit')
    if families.intersection(('multifringe96','fringe96fine')):additional+=['gram96q2','verify96q2','phase96q2']
    if any(f.startswith(('level192','angular')) for f in families):additional+=['mixed96','fastmixed96','verifymixed96','phase192','sparseneighbor192','fastgram192','verify192']
    fine48=bool(families.intersection(('band48','fine48','fine48fast','phasefit48v2','physical96'))) or any(f.startswith('nonuniform48') for f in families)
    if fine48:additional+=['phase48q2','fastgram48q2','verify48q2']
    for a in additional:native(a,True)
    folder=D/'words';folder.mkdir(exist_ok=True);gen=native('large_words');audit=native('audit_words')
    generated(D/'core12.bin',[native('generate_core')])
    specs=[(48,1,r) for r in (2,3)]+[(96,1,r) for r in range(3)]
    if any(f.startswith('level192') for f in families):specs.extend((192,1,r) for r in (0,1))
    if fine48:specs.extend((48,2,r) for r in (0,1,2))
    for n,q,r in specs:
        dst=folder/f'n{n}-q{q}-r{r}.bin';generated(dst,[gen,n,q,r]);dst.with_suffix('.complete').touch()
        if o.audit_lists:command(audit,n,q,r,dst)
    limits={'conditional96':[(96,1,900000),(48,1,550000)],'blenddepth96':[(96,1,900000),(48,1,550000)],'level192deep':[(96,1,100000),(192,1,280000)],'dualdepth96':[(96,1,900000),(48,1,550000)],'extended96':[(96,1,900000)],'multifringe96':[(96,1,900000),(96,2,350000)],'fringe96wide':[(96,1,900000)],'fringe96fine':[(96,2,350000)]}
    for n,q,limit in sorted({row for f in families for row in limits.get(f,[])}):
        command(sys.executable,'fringe_prepare.py',n,q,limit)
        if o.audit_lists:
            stem=folder/f'fringe{n}-q{q}-c{limit}';command(D/'fringe_audit',n,q,stem.with_suffix('.spec'),stem.with_suffix('.bin'))
    if o.family.startswith('nonuniform'):
        n=int(o.family.split('uniform')[1].split('d')[0]);dep=int(o.family.split('d')[-1]);q=2 if n==48 else 1
        for name in ('shifted_audit','shifted_words','grid_filter'):native(name)
        command(sys.executable,'shifted_prepare.py',n,q,dep)
        if o.audit_lists:command(sys.executable,'shifted_coverage.py',n,f'shift{n}q{q}d{dep}')
    if o.audit_lists:command(sys.executable,'-B','coverage_small.py')
if __name__=='__main__':main()
