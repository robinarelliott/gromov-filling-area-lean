"""Convex mixtures of 96-anchor forms with repeated separation on both parity types."""
import argparse,time
from pathlib import Path
from math import pi
import numpy as np
from scipy.optimize import linprog
from fixed24 import D,P,action
from nested24 import precise
import level96
def run(m):
    rng=np.random.default_rng(871925);f=m.folder;serial=60000
    while time.time()<1796045240 and not (f/'stop').exists():
        ss=[]
        for p in f.glob('scan-*.npz'):
            if int(p.stem.split('-')[-1])>=60000:continue
            try:
                with np.load(p) as z:ss.append((float(z['estimate']),p,z['x']))
            except (OSError,ValueError):pass
        if len(ss)<4:time.sleep(20);continue
        ordered=sorted(ss,reverse=True)[:30];vs=np.vstack([np.zeros(len(m.c)),*[z for _,_,z in ordered]])
        actions=float(action(m.parent))+vs@m.c;weights=np.full(len(vs),1/len(vs));sh=float(m.budget);AA=[];best=0.
        banks=[]
        for t in (0,1):
            bank=[]
            for pp in [f/f'hard{t}.npy',f/f'stress-latest{t}.npy']:
                if pp.exists():bank.extend(np.load(pp))
            banks.append(bank)
        for it in range(20):
            x=weights@vs;tabs=m.tables(x);topnorm=sh
            for t in (0,1):
                parts=[np.array(banks[t],int)]
                for h,size in enumerate(np.diff(m.starts[t])):parts.append(m.starts[t][h]+rng.integers(size,size=min(size,14000)))
                ix=np.unique(np.concatenate(parts));rr=m.extract(t,ix);v=m.scan(t,tabs,rr,13,False)[0]
                jj=np.argsort(v)[-120:];rr=rr[jj];ix=ix[jj];v,im,re=m.scan(t,tabs,rr,90,True)
                keep=np.argsort(v)[-35:];ex=keep[-9:];banks[t].extend(ix[ex])
                tf=(tabs[0],np.zeros_like(tabs[0])) if not t else tabs[1:];zz=[precise(tf,r,.002) for r in rr[ex]]
                topnorm=max(topnorm,float(v.max()),max(z[0].sum()/(2 if t else 4) for z in zz))
                q=np.vstack([rr[keep],rr[ex]]);im=np.vstack([im[keep],[z[1] for z in zz]]);re=np.vstack([re[keep],[z[2] for z in zz]])
                feat,raw=m.cuts(t,q,im,re);AA.extend(feat@vs.T+raw[:,None]-sh)
            score=(actions@weights)*pi*pi/topnorm
            if score>best:best=score;record=(x,topnorm,weights.copy())
            A=np.asarray(AA);sol=linprog(np.r_[actions[0]-actions,.64],A_ub=np.c_[A,-np.ones(len(A))],b_ub=np.zeros(len(A)),
                A_eq=np.r_[np.ones(len(vs)),0][None],b_eq=[1],bounds=[(0,1)]*len(vs)+[(0,None)],method='highs')
            assert sol.success,sol.message;weights=.3*weights+.7*sol.x[:-1]
        x,hn,ww=record;tmp=f/f'mix-{serial:05}.npz';np.savez_compressed(tmp,x=x,high=hn,estimate=best,weights=ww,sources=['base']+[p.name for _,p,_ in ordered])
        tmp.replace(f/f'scan-{serial:05}.npz');print('96 mixture',serial,'score',best,'norm',hn,flush=True);serial+=1;time.sleep(40)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='correct96');p.add_argument('--radial',action='store_true');o=p.parse_args()
    if o.radial:
        from radial96 import Radial
        m=Radial(o)
    else:m=level96.Model(o)
    run(m)
