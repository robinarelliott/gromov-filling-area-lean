"""Finite scalar-phase branching for exceptional direct and parity profiles."""
from fractions import Fraction
import numpy as np
from fixed24 import P
from phase_gaps import matrix,scalar
from phase_tree import certify,replay
def cover_profile(wt,r,target,stored,strict):
    # The physical objective is multi-affine. Its maximum over the disks is
    # attained on their boundary. The mixed diagonal term is nonnegative, so
    # the same reduction is valid for each parity quadratic form separately.
    assert np.all(wt[1][0,r,r]>=0)
    z=matrix(wt,r);R=z.real.astype(np.int64);I=z.imag.astype(np.int64)
    assert np.array_equal(R+1j*I,z)
    if stored:
        base=Fraction(stored['budget']);assert base<=target;replay(R,I,base,stored['tree']);return stored
    if strict:return
    h=z/P;low=scalar(h,np.random.default_rng(514313),starts=14)
    if low>float(target)-.09:return
    tree,count=certify(R,I,target,depth=7,maxnodes=185)
    if tree:
        replay(R,I,target,tree);return dict(budget=str(target),tree=tree,nodes=count)
