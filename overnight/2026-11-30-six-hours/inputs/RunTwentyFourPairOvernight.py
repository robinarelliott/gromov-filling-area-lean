"""Supervise three independent, restartable 24-pair searches on a fixed wall-clock budget."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

SOURCE = Path(__file__).resolve().parent
WORKERS = {
    "deep": ("SearchTwentyFourPairDeepOvernight.py", 241101),
    "fine": ("SearchTwentyFourPairFineOvernight.py", 241102),
    "planar": ("SearchTwentyFourPairPlanarOvernight.py", 241103),
}
BASELINE = "TwentyFourPair6069224.json"
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS")


def write_json(path, value):
    temp = path.with_suffix(".new")
    temp.write_text(json.dumps(value, indent=2)+"\n")
    temp.replace(path)


def available(python, source, env):
    missing = [name for name,_ in WORKERS.values() if not (source/name).is_file()]
    if missing:
        raise SystemExit("Missing search programs: " + ", ".join(missing))
    subprocess.run([python, "-B", "-c", "import numpy, scipy, clarabel"], env=env, check=True)
    for name, _ in WORKERS.values():
        subprocess.run([python, "-B", str(source/name), "--help"], cwd=source, env=env,
                       stdout=subprocess.DEVNULL, check=True, timeout=45)


def snapshot(directory):
    target = directory/"inputs"
    if target.exists():
        hashes = json.loads((directory/"inputs.json").read_text())
        for name,digest in hashes.items():
            if hashlib.sha256((target/name).read_bytes()).hexdigest() != digest:
                raise SystemExit(f"Frozen input changed: {name}")
        return target
    stage = directory/"inputs.partial"
    stage.mkdir(exist_ok=True)
    sources = {SOURCE/BASELINE}
    for pattern in ("*TwentyFourPair*.py","TwentyFourPair*.npz","TwentyFourPair*.json"):
        sources.update(SOURCE.glob(pattern))
    hashes = {}
    for path in sorted(sources):
        data = path.read_bytes()
        (stage/path.name).write_bytes(data)
        hashes[path.name] = hashlib.sha256(data).hexdigest()
    write_json(directory/"inputs.json", hashes)
    stage.rename(target)
    return target


def supervise(directory, seconds, python, env):
    lock = (directory/"supervisor.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("This run already has an active supervisor")
    source = snapshot(directory)
    available(python, source, env)
    state_path = directory/"run.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
    else:
        start = time.time()
        state = dict(start=start, deadline=start+seconds, baseline=BASELINE,
                     baseline_ratio="118285699/192352920", seconds=seconds)
    state.update(pid=os.getpid(), status="running")
    write_json(state_path,state)
    stopping = False
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    jobs = {}
    attempts = {key:0 for key in WORKERS}
    next_start = {key:0. for key in WORKERS}
    finished = {}
    try:
        while not stopping:
            now = time.time()
            left = int(state["deadline"]-now)
            if left<=0:
                break
            for key,(name,seed) in WORKERS.items():
                if key in finished:
                    continue
                if key in jobs:
                    proc = jobs[key]
                    code = proc.poll()
                    if code is None:
                        continue
                    del jobs[key]
                    print(f"{key} exited {code}, {left}s remain",flush=True)
                    if code==0:
                        finished[key]="completed"
                    elif attempts[key]>=4:
                        finished[key]=f"failed (exit {code})"
                    else:
                        next_start[key]=now+min(45,3**attempts[key])
                    continue
                if now<next_start[key]:
                    continue
                folder = directory/key
                folder.mkdir(exist_ok=True)
                # Leave a little time for each worker to flush its final checkpoint.
                budget = max(1,left-min(15,max(1,left//10)))
                args = [python,"-B","-u",str(source/name),"--output",str(folder),
                        "--seconds",str(budget),"--seed",str(seed)]
                with (folder/"worker.log").open("ab",buffering=0) as log:
                    jobs[key]=subprocess.Popen(args,cwd=source,env=env,stdin=subprocess.DEVNULL,
                                                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                attempts[key]+=1
                print(f"Started {key} PID {jobs[key].pid}",flush=True)
            if len(finished)==len(WORKERS):
                break
            time.sleep(min(2,max(.1,state["deadline"]-time.time())))
    finally:
        for proc in jobs.values():
            if proc.poll() is None:
                try: os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError: pass
        grace = time.monotonic()+8
        for key,proc in jobs.items():
            try:
                proc.wait(timeout=max(0.,grace-time.monotonic()))
            except subprocess.TimeoutExpired:
                try: os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError: pass
                proc.wait()
            finished[key] = "interrupted" if stopping else "time budget ended"
        state.update(status="interrupted" if stopping else "finished",
                     ended=time.time(), workers=finished)
        write_json(state_path,state)
        print(json.dumps(finished),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True,help="Unique run directory; reuse to resume")
    parser.add_argument("--seconds",type=int,default=9*3600)
    parser.add_argument("--python",default=sys.executable,help="Existing interpreter with the search dependencies")
    parser.add_argument("--check",action="store_true",help="Verify local dependencies and entry points")
    parser.add_argument("--detach",action="store_true",help="Submit a standalone job to macOS launchd")
    opts=parser.parse_args()
    if opts.seconds<=0:
        parser.error("seconds must be positive")
    directory=opts.output.resolve()
    python=os.path.abspath(opts.python)
    env=dict(os.environ,PYTHONUNBUFFERED="1",PYTHONDONTWRITEBYTECODE="1",**{key:"1" for key in THREADS})
    if opts.check:
        available(python,SOURCE,env)
        print("All three search programs and their Python dependencies are available.")
        return
    directory.mkdir(parents=True,exist_ok=True)
    label="org.gromov.filling."+hashlib.sha256(str(directory).encode()).hexdigest()[:16]
    state_path=directory/"run.json"
    if state_path.exists() and json.loads(state_path.read_text()).get("status")=="finished":
        # launchctl submit restarts a successful job. Retire this one-shot
        # registration, preserving its final state and every checkpoint.
        subprocess.run(["/bin/launchctl","remove",label],stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL,check=False)
        return
    if opts.detach:
        available(python,SOURCE,env)
        args=["/bin/launchctl","submit","-l",label,"-o",str(directory/"supervisor.log"),
              "-e",str(directory/"supervisor.err"),"--","/usr/bin/caffeinate","-i",
              python,"-B","-u",str(Path(__file__).resolve()),"--output",str(directory),
              "--seconds",str(opts.seconds),"--python",python]
        subprocess.run(args,check=True)
        print(f"Submitted {label}. Logs and frozen inputs live in {directory}")
    else:
        supervise(directory,opts.seconds,python,env)


if __name__=="__main__":
    main()
