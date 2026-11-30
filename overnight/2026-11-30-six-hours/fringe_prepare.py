from fringe_count import *
from pathlib import Path
import subprocess,os
def prepare(n,q,limit):
    folder=D/'words';key=f'fringe{n}-q{q}-c{limit}';spec=folder/(key+'.spec');raw=folder/(key+'.bin');flag=folder/(key+'.complete')
    if not flag.exists():
        entries=choices(n,q,limit);spec.write_text(''.join(f'{d} {a} {b} {number}\n' for (d,a,b),number,mass in entries))
        subprocess.run([D/'fringe_words',str(n),str(q),spec,raw],check=True);flag.touch()
    return spec,raw
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('n',type=int);p.add_argument('q',type=int);p.add_argument('cap',type=int);o=p.parse_args();prepare(o.n,o.q,o.cap)
