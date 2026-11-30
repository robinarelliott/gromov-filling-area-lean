"""Change distance-bin widths while preserving the legal word set and the certified norm."""
import argparse,json
from fractions import Fraction
from math import pi
from types import SimpleNamespace
import numpy as np
from scipy.optimize import linprog
from fixed24 import D,P,action,put
from fringe_fit import table_from
def quad(w,grid,wantgrad=True):
    n,b,_=w.shape;q=b//n;s=np.asarray(grid);width=np.diff(s)
    assert len(s)==b+1 and np.allclose(s+s[::-1],s[-1],atol=1e-10,rtol=0) and np.all(width>0)
    if s.dtype.kind in 'iu':
        # For integer breakpoints in units of 1/scale, use twice the area of
        # each clipped bin rectangle. Prefix integrals are exact int64.
        unit=int(s[-1])//b;assert int(s[-1])==b*unit
    else:unit=s[-1]/b
    grad=np.zeros(b+1,float);total=0;ends=s[1:-1];ii=np.arange(b)[:,None];y0=s[:-1][None,:];y1=s[1:][None,:]
    for d in range(1,n):
        h=q*d*unit;B=s[-1]
        def diagpiece(k):
            # Integral rectangle of 1[x+y<=k], doubled.
            return np.maximum(0,k-s[:-1,None]-y0)**2-np.maximum(0,k-s[1:,None]-y0)**2-np.maximum(0,k-s[:-1,None]-y1)**2+np.maximum(0,k-s[1:,None]-y1)**2
        # Outside the boundary diamond there are four corner triangles, with
        # disjoint interiors. Grid symmetry converts the other three by reflection.
        corner=diagpiece(h);side=diagpiece(B-h)
        mm=2*width[:,None]*width[None,:]-corner-corner[::-1,::-1]-side[:,::-1]-side[::-1,:]
        if s.dtype.kind in 'iu':
            assert mm.min()>=0 and int(abs(w[d]).max())*int(mm.sum())*(n-d)<2**63
            total+=(n-d)*int((w[d]*mm).sum())
        else:total+=(n-d)*np.sum(w[d]*mm)
        if wantgrad:
            lo=abs(ends-h);hi=B-abs(B-ends-h)
            ov=np.maximum(0,np.minimum(hi[:,None],y1)-np.maximum(lo[:,None],y0))
            grad[1:-1]+=2*(n-d)*np.sum((w[d,:-1]-w[d,1:])*ov,axis=1)
    if s.dtype.kind in 'iu':return Fraction(total,2*int(s[-1])**2*P),grad
    return total/(2*s[-1]**2*P),grad/(s[-1]**2*P)
def fractions_ok(k,n):
    b=len(k)-1;q=b//n;U=int(k[-1])//b
    assert b==n*q and k[0]==0 and k[-1]==b*U and U>0
    assert np.all(k+k[::-1]==b*U) and np.all(np.diff(k)>0)
    # A jump by q+1 bins would span q whole interior bins.
    assert np.all(k[1+q:b]-k[1:b-q]>=q*U)
def optimise(w):
    n,b,_=w.shape;q=b//n;s0=np.arange(b+1,dtype=float);A=[];rhs=[];E=[];eb=[]
    def coeff(i,j):
        v=np.zeros(b+1);v[i]+=1;v[j]-=1;return v
    for j in range(1,b-q):A.append(coeff(j,j+q));rhs.append(-q)
    for j in range(b):A.append(coeff(j,j+1));rhs.append(-.06)
    for j in range(b//2+1):
        v=np.zeros(b+1);v[j]+=1;v[b-j]+=1;E.append(v);eb.append(b)
    cur=s0.copy();a0=action(w);val,_=quad(w,cur);assert abs(val-float(a0))<1e-6
    for it in range(35):
        val,g=quad(w,cur);res=linprog(-g,A_ub=A,b_ub=rhs,A_eq=E,b_eq=eb,bounds=[(0,0)]+[(0,b)]*(b-1)+[(b,b)],method='highs');assert res.success
        dr=res.x-cur;gain=g@dr
        if gain<1e-5:break
        step=.75
        for _ in range(16):
            z=cur+step*dr;new=quad(w,z,False)[0]
            if new>val+step*gain*.05:break
            step*=.5
        if new<=val+1e-7:break
        cur=z
    # Quantise the displacements. Translation inequalities survive monotone
    # rounding, and taking reflected entries explicitly preserves antisymmetry.
    U=1024;del0=np.rint(U*(cur-s0)).astype(np.int64);del0[b//2+1:]=-del0[:b//2][::-1]
    k=U*np.arange(b+1)+del0;fractions_ok(k,n);ac,_=quad(w,k,False)
    return k,ac
def make(fam,doc):
    if fam in ('exacthull96','couple96','rebased96','correct96'):return table_from(fam,doc)
    if fam=='blenddepth96':
        import blenddepth96
        m=blenddepth96.Model(SimpleNamespace(output=fam));w=blenddepth96.exact(m,doc)[0]
    elif fam in ('extended96','dualdepth96','conditional96','interior96'):
        import importlib,replay96
        m=importlib.import_module(fam).Model(SimpleNamespace(output=fam));w=replay96.reconstruct(m,doc)[0]
    elif fam in ('level192next','level192deep','level192final','level192'):
        import level192
        if fam=='level192deep':import deep192 as level192
        m=level192.Model(SimpleNamespace(output=fam));w=m.tables(doc,True)[0]
    else:return table_from(fam,doc)
    B=2*Fraction(doc['budget']);assert action(w)/B==Fraction(doc['ratio']);return w,B
def main():
    p=argparse.ArgumentParser();p.add_argument('family');p.add_argument('file');p.add_argument('--output');o=p.parse_args()
    doc=json.loads((D/o.file).read_text());w,B=make(o.family,doc);k,ac=optimise(w);ratio=ac/B
    print(o.family,doc['area'],'optimized grid',float(ratio)*pi*pi,'gain',float((ac-action(w))/B)*pi*pi,'break displacements',np.round(k/1024-np.arange(len(k)),2).tolist(),flush=True)
    if o.output and ratio>Fraction(doc['ratio']):put(D/o.output,dict(parent_family=o.family,parent_file=o.file,parent_ratio=doc['ratio'],breakpoints=k.tolist(),scale=1024,ratio=str(ratio),action=str(ac),physical_budget=str(B),area=float(ratio)*pi*pi))
if __name__=='__main__':main()
