"""Check signed cyclic/reversal invariance on all entries and the area quadrature."""
import argparse,json
from pathlib import Path
from fractions import Fraction
import numpy as np
from fixed24 import D,P,action

def physical(w):
    n=len(w)
    assert np.array_equal(w,w.transpose(0,2,1))
    assert np.array_equal(w,w[:,::-1,::-1])
    for d in range(1,n):assert np.array_equal(w[d],w[n-d,:,::-1].T),('signed rotation',n,d)
def mixed(k):
    n=len(k)
    for d in range(1,n):
        assert np.array_equal(k[d],k[d].T)
        assert np.array_equal(k[d],k[d,::-1,::-1])
        assert np.array_equal(k[d],-k[n-d,:,::-1].T),('signed rotation in real allowance',n,d)
    dd=k[0].diagonal();assert np.array_equal(dd,dd[::-1])
def run(o):
    doc=json.loads(o.proof.read_text());folder=o.folder
    if o.family=='hybrid':
        import hybrid_replay as h
        m=h.Model(argparse.Namespace(output=folder,depth=2));w,k,b=h.make(m,doc)
    elif o.family=='correct':
        import strong48 as h
        m=h.Strong(argparse.Namespace(output=folder,depth=3));w,k,b=h.make(m,doc)
    elif o.family=='coarse':
        import coarse48 as h
        m=h.Model(argparse.Namespace(output=folder,depth=3));w,k,b=m.exact(doc)
    elif o.family=='nested':
        import nested24 as f, nested_replay as h
        m=f.Model();tabs=h.unpack(m,doc);physical(tabs[0][0]);physical(tabs[1][0][:,4:20,4:20]);mixed(tabs[1][1][:,4:20,4:20]);print('Nested signed symmetries passed');return
    else:
        import dense_circle as h
        m=h.Model(argparse.Namespace(output=folder,anchors=doc['anchors']))
        (w,k),a=m.exact(doc);physical(w);mixed(k)
        fac=np.array(doc['factors'],np.int64);gr=fac@fac.transpose(0,1,3,2);eff=(gr[:,0]-gr[:,1])/1024**2
        g=eff[:,m.G[:,None],m.G]*m.signs;n=m.N
        direct=0.
        for d in range(1,n):
            z=np.einsum('k,kab->ab',m.sn[:,d]/m.denom,g)
            weight=z/m.m
            if d%m.m==0:weight+=w[d//m.m]/P-.5*z
            b=h.cells(n,d).reshape(48,n//48,48,n//48).sum((1,3))
            direct+=(n-d)*np.sum(weight*b)/(2.*n*n*m.m)
        assert abs(direct-float(a))<2e-8,(direct,float(a))
        assert a/Fraction(doc['budget'])==Fraction(doc['ratio'])
        print('Dense signed symmetries and direct angular action passed',direct);return
    physical(w);mixed(k);physical(b)
    assert action(b)/(2*Fraction(doc['budget']))==Fraction(doc['ratio'])
    print('Signed symmetries and exact action passed',doc['ratio'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('family');p.add_argument('folder');p.add_argument('proof',type=Path);run(p.parse_args())
