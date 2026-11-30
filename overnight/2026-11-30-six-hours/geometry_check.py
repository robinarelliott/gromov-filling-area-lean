"""Check the action directly by integrating each boundary parallelogram in vertical slices."""
from fractions import Fraction
import argparse,json
from pathlib import Path
import numpy as np
from fixed24 import D,P,action
from adaptive_bins import make
from structure_check import physical
def vertical(w,s):
    n,b,_=w.shape;U=int(s[-1]);step=U//n;assert U==n*step and len(s)==b+1
    weights=np.diff(s);tot=0;den=2*U*U*P
    for d in range(1,n):
        t=step*d
        # Lower and upper endpoints of a vertical slice are piecewise affine.
        # Split also when an endpoint passes through any horizontal grid line.
        x=np.unique(np.clip(np.r_[s,t+s,t-s,U-t+s,U-t-s],0,U));l=x[:-1];r=x[1:];bins=np.searchsorted(s,l,side='right')-1
        pref=np.c_[np.zeros(b,np.int64),np.cumsum(w[d]*weights[None,:],axis=1)]
        def primitive(y):
            ix=np.minimum(b-1,np.searchsorted(s,y,side='right')-1)
            return pref[bins,ix]+(y-s[ix])*w[d,bins,ix]
        def length(x):
            lower=abs(x-t);upper=U-abs(U-x-t)
            return primitive(upper)-primitive(lower)
        areas=length(l)+length(r)
        term=sum(int(v)*int(width) for v,width in zip(areas,r-l));tot+=(n-d)*term
    return Fraction(tot,den)
def clipped_rectangle(n,d,left,right,bottom,top):
    knots=sorted({left,right}|{x for y in (bottom,top) for x in (d-y,d+y,y-d,2*n-d-y) if left<x<right}|{x for x in (d,n-d) if left<x<right})
    def length(x):
        return max(0,min(top,n-abs(n-x-d))-max(bottom,abs(x-d)))
    return sum((b-a)*(length(a)+length(b)) for a,b in zip(knots,knots[1:]))
def angular_action(m,doc):
    (w,_),reference=m.exact(doc)
    area=vertical(w,np.arange(97));n=m.N;q=m.m;h2=1024**2
    fac=np.asarray(doc['factors'],dtype=object);fg=fac@fac.transpose(0,1,3,2);diff=fg[:,0]-fg[:,1]
    keep=np.flatnonzero(m.G<m.S);modes=m.sn.astype(object)
    for bins,factor in ((n,Fraction(1,2*n*n*q*q)),(96,Fraction(-1,4*96*96))):
        width=bins//96
        for lag in range(1,bins):
            sn=modes[:,lag*(n//bins)];total=0
            for a in keep.tolist():
                for b in keep.tolist():
                    mass=clipped_rectangle(bins,lag,width*a,width*(a+1),width*b,width*(b+1))
                    if mass:
                        gram=diff[:,m.G[a],m.G[b]]
                        total+=mass*int(sn@(gram*m.signs[:,a,b]))
            area+=factor*Fraction((bins-lag)*total,m.denom*h2)
    assert area==reference,(area,reference)
    return area
def check(family,path):
    doc=json.loads(path.read_text())
    if family.startswith('angular'):
        from types import SimpleNamespace
        import dense96
        m=dense96.Model(SimpleNamespace(output=family,anchors=doc['anchors'],depth=doc['depth']))
        a=angular_action(m,doc);budget=Fraction(doc['budget']);assert str(a/budget)==doc['ratio']
        print('Independent angular boundary integral passed. Action',a,'budget',budget,'ratio',a/budget,flush=True)
        return a,budget
    if family.startswith('nonuniform'):
        import shifted_fit
        from types import SimpleNamespace
        m=shifted_fit.Model(SimpleNamespace(n=doc['n'],depth=doc['depth'],output=family));w=m.table(doc['delta']);s=m.grid;budget=Fraction(doc['physical_budget'])
    elif family=='multifringe96':
        import multifringe96
        m=multifringe96.Joint();w=m.tables(doc)[1];s=np.arange(w.shape[1]+1);budget=2*Fraction(doc['budget'])
    else:
        w,budget=make(family,doc);s=np.arange(w.shape[1]+1)
    physical(w);a=vertical(w,s);ratio=a/budget;assert str(ratio)==doc['ratio'],(ratio,doc['ratio'])
    print('Signed symmetries and independent boundary-slice integral passed. Action',a,'physical comass budget',budget,'ratio',ratio,flush=True)
    return a,budget
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('family');p.add_argument('proof',type=Path);o=p.parse_args();check(o.family,o.proof)
