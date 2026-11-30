"""Keep immutable snapshots of published 24-pair deep-search candidates."""
import argparse
import fcntl
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np

# A feasible half-grid word and rational vectors in the unit disk.
ROW = (3,4,6,7,9,11,13,13,15,17,18,20,22,24,26,28,30,32,34,36,38,40,42,43)
VECTORS = ((96478,26305),(74031,67225),(65530,75536),(38361,92349),
           (40337,91503),(27038,96275),(19360,98108),(-27764,96068),
           (-37203,92821),(-36785,92988),(-53511,84477),(-47262,88126),
           (-56288,82653),(-65272,75759),(-67738,73562),(-62274,78242),
           (-68901,72474),(-65676,75409),(-67061,74180),(-60934,79290),
           (-49416,86937),(-61418,78916),(-69070,72313),(-96647,25675))
VECTOR_SCALE = 100000


def witness_entries():
    assert all(x*x+y*y <= VECTOR_SCALE**2 for x,y in VECTORS)
    assert all(0 <= a < 48 for a in ROW)
    assert all(abs(a-b) <= 2 for a,b in zip(ROW, (*ROW[1:],47-ROW[0])))
    for j,(u,v) in enumerate(VECTORS):
        for i,(x,y) in enumerate(VECTORS[:j]):
            yield (j-i,ROW[i],ROW[j]), x*v-y*u


def norm_floor(half, scale):
    total = sum(int(half[index])*det for index,det in witness_entries())
    return Fraction(abs(total), scale*VECTOR_SCALE**2)


def archive(data, directory):
    digest = hashlib.sha256(data).hexdigest()
    with np.load(io.BytesIO(data),allow_pickle=False) as saved:
        iteration = int(saved["iteration"])
        profiles = int(saved["profiles"])
    target = directory/f"candidate-{iteration:08d}-{profiles}-{digest}.npz"
    directory.mkdir(exist_ok=True,parents=True)
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".candidate-") as temp:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
            try:
                os.link(temp.name,target)
            except FileExistsError:
                pass
    return target


def watch(run):
    deep = run/"deep"
    directory = deep/"archive"
    directory.mkdir(exist_ok=True)
    with (directory/"watch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        last = None
        while True:
            # Opening first pins the inode even if the worker publishes mid-read.
            with (deep/"candidate.npz").open("rb") as source:
                stat = os.fstat(source.fileno())
                key = stat.st_ino,stat.st_mtime_ns
                if key != last:
                    data = source.read()
                    target = archive(data,directory)
                    with np.load(io.BytesIO(data),allow_pickle=False) as saved:
                        action = Fraction(int(saved["action_numerator"]),int(saved["action_denominator"]))
                        lower = norm_floor(saved["half"],2048)
                        cap = math.inf if not lower else math.pi**2*float(action/lower)
                        print(f"{target.name} sampled={float(saved['search_estimate']):.9f} "
                              f"witness_cap={cap:.9f}",flush=True)
                    last = key
            state = json.loads((run/"run.json").read_text())
            if state["status"] != "running" or time.time() > state["deadline"]+60:
                return
            time.sleep(0.5)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch",type=Path,required=True,metavar="RUN")
    watch(parser.parse_args().watch)
