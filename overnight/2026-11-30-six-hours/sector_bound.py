"""A finite unit-circle sector cover with exact Hermitian Gram acceptance."""
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import argparse,json
import numpy as np
from scipy.linalg import cholesky,cho_solve
from fixed24 import P,D
from nested24 import precise
from VerifyTwentyFourPair6017 import tighten_diagonal
from phase_gaps import matrix

def cover(n):
    quarter=[(1,0,1)]
    if n==8:quarter += [(20,21,29)]
    elif n==16:quarter += [(12,5,13),(20,21,29),(5,12,13)]
    elif n!=4:raise ValueError(n)
    dirs=[]
    for i in range(4):
        dirs+=quarter;quarter=[(-b,a,d) for a,b,d in quarter]
    c={4:Fraction(7,10),8:Fraction(91,100),16:Fraction(39,40)}[n]
    for j,((a,b,d),(x,y,e)) in enumerate(zip(dirs,dirs[1:]+dirs[:1])):
        assert a*a+b*b==d*d and a*y-b*x>0 and Fraction(d*e+a*x+b*y,2*d*e)>=c*c
    return dirs,c
def fit(h):
    def attempt(start):
        dg=tighten_diagonal(h,start,sm=.003)
        z=cho_solve((cholesky(np.diag(dg)-h,lower=True),True),np.eye(len(h)))
        r=1/np.sqrt(z.diagonal().real);z*=r[:,None]*r
        return dg,z
    return attempt(np.sum(abs(h),axis=1))
def exact_diagonal(real,imag,d):
    n=len(d);xx=np.diag(np.asarray(d,np.int64))-real;yy=-imag
    assert max(int(abs(xx).max()),int(abs(yy).max()))<2**27
    h=xx+1j*yy;margin=.65*np.linalg.eigvalsh(h)[0]
    if margin<=0:return False
    try:l=np.linalg.cholesky(h-margin*np.eye(n))
    except np.linalg.LinAlgError:return False
    for s in (8192,16384,32768):
        a=np.rint(l.real*s).astype(np.int64);b=np.rint(l.imag*s).astype(np.int64)
        bound=max(int(abs(a).max()),int(abs(b).max()))
        if 2*n*bound**2>=2**63:continue
        if int((a*a+b*b).sum(1).max())>=2**60 or max(int(abs(xx).max()),int(abs(yy).max()))*s*s>=2**60:continue
        r=s*s*xx-a@a.T-b@b.T;im=s*s*yy-b@a.T+a@b.T
        assert n*(int(abs(r).max())+int(abs(im).max()))<2**62
        if np.all(r.diagonal()>=(abs(r)+abs(im)).sum(1)-abs(r.diagonal())):return True
    return False
def replay(real,imag,target,cert):
    i,j=cert['pair'];n=len(real);dirs,c=cover(cert['sectors'])
    assert 0<=i<j<n and len(cert['branches'])==len(dirs)
    for (a,b,d),(mult,diag) in zip(dirs,cert['branches']):
        assert isinstance(mult,int) and mult>=0 and len(diag)==n
        r=real.copy();im=imag.copy();r[i,j]+=mult*a;r[j,i]+=mult*a;im[i,j]+=mult*b;im[j,i]-=mult*b
        assert sum(diag)<=2*P*target+2*mult*d*c
        assert exact_diagonal(r,im,diag)
    return True
def prove(real,imag,target,tries=4):
    n=len(real);h=(real+1j*imag)/P;dg,z=fit(h);base=dg.sum()/2;gap=base-float(target)
    if gap<=0:return
    i0,j0=np.triu_indices(n,1);order=np.argsort(abs(z[i0,j0]));pairs=[]
    for key in order:
        i,j=int(i0[key]),int(j0[key])
        if any(min(abs(i-a)+abs(j-b),abs(i-b)+abs(j-a))<=6 for a,b in pairs):continue
        pairs.append((i,j))
        if len(pairs)>=tries:break
    for ns in (4,8,16):
        dirs,c=cover(ns)
        for i,j in pairs:
            rho=abs(z[i,j]);needed=max(1.,gap/max(.02,float(c)-rho))
            branches=[]
            # Certify the direction aligned with the relaxed correlation first.
            order=sorted(range(ns),key=lambda d:-(z[j,i]*complex(dirs[d][0],dirs[d][1])/dirs[d][2]).real)
            for v in order:
                a,b,den=dirs[v];ok=False
                for factor in (1.4,2.4,4.,7.,12.,22.):
                    mult=max(1,round(needed*factor*P/den));r=real.copy();im=imag.copy()
                    r[i,j]+=mult*a;r[j,i]+=mult*a;im[i,j]+=mult*b;im[j,i]-=mult*b
                    bound=2*P*target+2*mult*den*c
                    diagonal,_=fit((r+1j*im)/P);di=np.ceil(P*diagonal).astype(np.int64)
                    pad=(int(bound)-int(di.sum()))//n
                    if pad<0:continue
                    di+=pad
                    if exact_diagonal(r,im,di):
                        branches.append((v,[int(mult),di.tolist()]));ok=True;break
                if not ok:break
            if len(branches)==ns:
                cert=dict(pair=[i,j],sectors=ns,branches=[b for _,b in sorted(branches)])
                assert replay(real,imag,target,cert);return cert
def main(o):
    if o.family=='96':
        import level96 as f,replay96 as rp
        m=f.Model(argparse.Namespace(output='correct96'));b,_,_=rp.reconstruct(m,rp.export(m,np.load(m.folder/o.scan)['x']));r=m.extract(0,np.array([o.row]))[0];target=2*Fraction(o.target)
    else:
        import fine48 as f
        m=f.Model(argparse.Namespace(output='fine48fast',q=2,depth=2));b=m.physical(m.doc(np.load(m.folder/o.scan)['x']));r=m.extract(np.array([o.row]))[0];target=Fraction(o.target)
    h=matrix((b,np.zeros_like(b)),r);real=h.real.astype(np.int64);imag=h.imag.astype(np.int64)
    z=prove(real,imag,target);print('sector certification',bool(z),'target',target, 'pair and sectors', (z['pair'],z['sectors']) if z else None,flush=True)
    if z:(D/f'sector-{o.family}-{o.row}.json').write_text(json.dumps(dict(target=str(target),scan=o.scan,row=o.row,certificate=z)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('family');p.add_argument('scan');p.add_argument('row',type=int);p.add_argument('target');main(p.parse_args())
