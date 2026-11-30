"""Compare the cached 24/12 and short 48 profile lists with their defining generators."""
import tempfile,subprocess
from pathlib import Path
from fixed24 import D,grid,parent,cases
from doubling import rows
import numpy as np
def run():
    ps=cases();slots,_=parent.extra_slots(48,3,4)
    parts=[grid.representatives(2,k) for k in (0,1,2)]+[parent.inherited.transition_profiles(slots),2*grid.representatives(1,2),2*parent.shell_three(),4*parent.inherited.interior_profiles()]
    assert np.array_equal(ps,np.vstack(parts));print('24-pair cached panels match',list(map(len,parts)),flush=True)
    core=np.memmap(D/'core12.bin',np.uint8,'r').reshape(-1,12);assert np.all(core[1:,0]>=core[:-1,0]) and min(core[:,0])==4 and max(core[:,0])==11
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'orbits.bin'
        for k in range(4,12):
            core[core[:,0]==k].tofile(f);subprocess.run([D/'audit_words','12','2',str(k),f],check=True)
        for k in (0,1):
            np.array(sorted(r for r in rows(48,k) if min(r)==k),np.uint8).tofile(f);subprocess.run([D/'audit_words','48','1',str(k),f],check=True)
if __name__=='__main__':run()
