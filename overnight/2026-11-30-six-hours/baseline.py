from fractions import Fraction
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'inputs'))
import SearchTwentyFourPairPlanarOvernight as planar
import VerifyTwentyFourPairUnitDepthThree as parent
import numpy as np

OLD=(-4036,-2127,68,484,-80,2859,2888,2173,30,1646,621,4718,6516,-2571,-1392,-1898,996,594,1100,4000,1894,848,1358,-8634,-9547,480,203,214,-4119,2397,1169,-1653,849,1096,25,-126,-2465,-775,-300,-484,411,-3954,2307,-152,-226,-154,514,8269,5092,889,249,260,921,-2858,-876,-564,-996,-1070,-347,-3345,-119,1102,57,88,-47,-120,8,74)
def weights(check=False):
    keys,slots,_,rows=planar.panel(2,1)
    table=parent.weight_tables()[1]+np.array([0]+[round(Fraction(21*x,20)) for x in OLD])[slots]
    assert len(keys)==len(OLD) and len(rows)==1300
    report=planar.report(table,2,parent.BUDGET)
    assert report['ratio']=='591822619/962297856'
    if check:
        assert planar.certify(table,rows,parent.BUDGET,np.random.default_rng(16725))
        print('Verified',len(rows),report,flush=True)
    return table
if __name__=='__main__':
    weights(True)
    if '--parents' in sys.argv:
        parent.inherited.verify()
        parent.verify()
