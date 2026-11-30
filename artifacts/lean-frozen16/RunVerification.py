"""Build the generated finite witnesses in small Lean modules with independent checks."""
from pathlib import Path
import concurrent.futures, itertools, os, subprocess, sys, time
import argparse, shutil

def make_chunks(directory):
    chunks=[]
    for tag,expected in [(48,28260),(24,24155),(12,544419),(6,4641)]:
        total=0
        with (directory/"witnesses"/f"band-{tag}.txt").open() as rows:
            for number in itertools.count():
                part=list(itertools.islice(rows,4096))
                if not part: break
                name=f"Frozen16Batch{tag}_{number:03d}"
                path=directory/f"{name}.txt"
                path.write_text("".join(part))
                (directory/f"{name}.lean").write_text(
                    f'import Frozen16Compute\nnamespace {name}\nopen Frozen16\n'
                    f'def ws := readBatch (include_str "{path.name}")\n'
                    f'set_option maxRecDepth 32768 in\n'
                    f'theorem checked : ws.length = {len(part)} ∧ checkBatch {tag} ws=true := by native_decide\n'
                    f'end {name}\n')
                chunks.append((tag,name,len(part)));total+=len(part)
        assert total==expected
    return chunks

def run(directory,tc,env,workers):
    chunks=make_chunks(directory);start=time.monotonic()
    def check(item):
        tag,name,sz=item
        source=directory/f"{name}.lean"
        out=directory/f"{name}.olean"
        proc=subprocess.run([str(tc/"lean"),"-j","1","--plugin="+str(directory/f"libFrozen16Compute{suffix}"),
                             "-o",str(out),str(source)],cwd=directory,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if proc.returncode:
            raise RuntimeError(f"{name}: {proc.stdout[-1400:]}")
        return sz
    total=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(check,item) for item in chunks]
        try:
            for job in concurrent.futures.as_completed(jobs):
                total+=job.result()
                print(f"Lean checked {total:,}/601,475 rows ({time.monotonic()-start:.0f}s)",flush=True)
        except BaseException:
            for j in jobs:j.cancel()
            raise
    assert total==601475
    return chunks

def run_proof_groups(d,tc,env):
    for tag in (48,24,6,12):
        chunks=sorted(d.glob(f'Frozen16Batch{tag}_*.lean'))
        names=[p.stem for p in chunks]
        assert len(names)=={48:7,24:6,6:2,12:133}[tag]
        source='import Frozen16Coverage\n'+''.join('import '+n+'\n' for n in names)
        source+='set_option maxRecDepth 16384\nset_option maxHeartbeats 0\n'
        source+=f'namespace Frozen16Band{tag}\nopen Frozen16\n'
        source+='def rows : List Witness := '+ ' ++ '.join(n+'.ws' for n in names)+'\n'
        source+=f'theorem covered : covers {tag} rows = true := by native_decide\n'
        source+=f'theorem all_checked : checkBatch {tag} rows=true := by\n  unfold rows checkBatch\n'
        source+='  simp only [List.all_append, Bool.and_eq_true]\n'
        # An explicit tree of propositional conjunctions avoids simp unfolding witnesses.
        hyps=[n+'.checked.2' for n in names]
        from functools import reduce
        source+='  exact '+reduce(lambda a,b:'⟨'+a+','+b+'⟩',hyps)+'\n'
        source+=f'end Frozen16Band{tag}\n'
        path=d/f'Frozen16Band{tag}.lean';path.write_text(source)
        cmd=[str(tc/'lean'),'-j','1','--plugin='+str(d/f'libFrozen16Compute{suffix}'),'--plugin='+str(d/f'libFrozen16Coverage{suffix}'),'-o',str(path.with_suffix('.olean')),str(path)]
        print("Checking independent profile coverage",tag,flush=True)
        subprocess.run(cmd,cwd=d,env=env,check=True)
        print('Covered band',tag,flush=True)

suffix = ".dylib" if sys.platform == "darwin" else ".so"

SURFACE_MODULES = """
FillingGridNumbers FillingCertificateInput FillingSignedRows
Frozen16DistanceCoordinates Frozen16FiberCoverage Frozen16SquareCoverage Frozen16Diamond
Frozen16DiamondBoundary Frozen16LocalizedStrip Frozen16RiemannianStrip Frozen16BoundaryTrapezoids
Frozen16AnchorInterpolation Frozen16BoundaryIntegral Frozen16CellMaps Frozen16RiemannianBoundary
Frozen16CellDifferentials Frozen16PhysicalProfile Frozen16ChartRows Frozen16FineWordBudget
Frozen16RiemannianRegular Frozen16RiemannianUpper Frozen16RiemannianArea
""".split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mathlib_project", type=Path, help="Mathlib v4.33.1 project, or the pinned surface project for --surface")
    parser.add_argument("build_dir", type=Path, help="new or empty output directory")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--surface", action="store_true", help="Check the complete Riemannian surface theorem on Lean 4.29.0")
    parser.add_argument("--pairs", type=int, choices=(24, 96), help="Generate the selected certificate and run its Lean proof")
    parser.add_argument("--certificate", type=Path, help="Use existing integer inputs. Add --pairs 96 to replay the 96-pair norm components.")
    parser.add_argument("--profile-start", type=int, default=0, help="First 96-pair replay row in each interior list")
    parser.add_argument("--profile-count", type=int, default=1, help="Number of rows to prove from each 96-pair interior list")
    args = parser.parse_args()
    if args.profile_start < 0 or args.profile_count <= 0:
        parser.error("Profile start must be nonnegative and count must be positive")
    if (args.profile_start != 0 or args.profile_count != 1) and args.pairs != 96:
        parser.error("Profile slices apply to --pairs 96")
    if args.certificate and args.pairs == 24:
        parser.error("Use --pairs 24 to regenerate the 24-pair proof witnesses")
    args.surface = args.surface or args.pairs is not None or args.certificate is not None
    geometry_only = args.pairs == 96 or args.certificate is not None
    if args.workers < 1:
        parser.error("--workers must be positive")
    d = args.build_dir.resolve()
    d.mkdir(parents=True, exist_ok=True)
    if any(d.iterdir()):
        parser.error("Choose an empty build directory")
    project = args.mathlib_project.resolve()
    def lake_output(*command):
        return subprocess.check_output(["lake","env",*command],cwd=project,text=True).strip()
    tc = Path(lake_output("lean","--print-prefix"))/"bin"
    version = "4.29.0" if args.surface else "4.33.1"
    if f"version {version}," not in subprocess.check_output([tc/"lean","--version"],text=True):
        parser.error(f"Use Lean {version} for this verification")
    if args.surface:
        revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=project,text=True).strip()
        if revision != "d63b2618df02cb9c8bee04d6612b5241079949c9":
            parser.error("Use the pinned lowrank/gromov-filling-lower-bound revision listed in the README")
    src = Path(__file__).resolve().parent
    if args.certificate:
        data_files = ["parameters.txt", "weights.txt"]
        if args.pairs == 96:
            from Generate96Norm import write_proofs
            data_files += ["outer-diagonals.txt", "mode-allowance.txt", "mode-coupling.txt",
                           "direct-profiles.txt", "parity-profiles.txt", "parity-weights.txt"]
        for name in data_files:
            shutil.copyfile(args.certificate / name, d / name)
        if args.pairs == 96:
            write_proofs(d)
    elif args.surface:
        if args.pairs == 96:
            replay = Path(os.environ.get("FILLING_REPLAY", src.parent.parent / "overnight/2026-11-30-six-hours")).resolve()
            generator = [src / "Generate96.py", replay, d, "--profile-start", str(args.profile_start),
                         "--profile-count", str(args.profile_count)]
        else:
            generator = [src / "Generate24.py", d]
        subprocess.run([sys.executable, "-B", *generator], check=True)
    if not geometry_only:
        subprocess.run([sys.executable, "-B", src/"GenerateFrozen16Witnesses.py", d/"witnesses"], check=True)
    if args.surface:
        targets = ["GromovFilling.Lemma54Area", "GromovFilling.RiemannianFiniteResonantAE", "GromovFilling.RiemannianLipschitzDerivative"]
        if not geometry_only or args.pairs == 96:
            targets.append("+Batteries.Data.Nat.Basic:dynlib")
        subprocess.run(["lake", "build", *targets], cwd=project, check=True)
    leanpath = [str((project/x).resolve()) for x in lake_output("printenv","LEAN_PATH").split(os.pathsep) if x]
    env = dict(os.environ, LEAN_PATH=os.pathsep.join([str(d)]+leanpath))
    for f in src.glob("*.lean"):
        shutil.copyfile(f,d/f.name)
    native_dependencies = []
    if args.surface:
        for f in (src/"riemannian").glob("*.lean"):
            shutil.copyfile(f,d/f.name)
    if args.surface and (not geometry_only or args.pairs == 96):
        # The same Nat.sqrt operation is exported by Batteries on Lean 4.29.
        compute = d/"Frozen16Compute.lean"
        compute.write_text("import Batteries.Data.Nat.Basic\n" + compute.read_text())
        stem = "batteries_Batteries_Data_Nat_Basic" + suffix
        candidates = [Path(path)/name for path in leanpath for name in (stem,"lib"+stem)]
        native_dependencies.append(next(lib for lib in candidates if lib.is_file()))
    def checked(*command):
        subprocess.run(command,cwd=d,env=env,check=True)
    def library(name):
        return d/("lib"+name+suffix)
    def compile_lean(name,plugins=(),native=False):
        opts = ["--plugin="+str(library(p)) for p in plugins]
        if native:
            opts.extend(["-c",str(d/(name+".c"))])
        checked(tc/"lean","-j","1",*opts,"-o",d/(name+".olean"),d/(name+".lean"))
        if native:
            checked(tc/"leanc","-DLEAN_EXPORTING","-O3","-shared","-fPIC","-o",
                    library(name),d/(name+".c"),*native_dependencies,*(library(p) for p in plugins))
    if args.surface:
        for name in SURFACE_MODULES:
            compile_lean(name)
        if args.pairs == 96:
            compile_lean("Frozen16Compute", native=True)
            for name in ("Frozen16Proof", "FillingDirectNorm", "Filling96Outer", "Filling96Rotations",
                         "Generated96Outer", "Filling96Kernel", "Generated96Kernel", "Filling96Parity",
                         "Filling96Profiles", "Generated96Profiles", "Filling96Certificate"):
                compile_lean(name, ["Frozen16Compute"])
            print("Lean verified all endpoint words, the rounded kernel and the supplied interior batches.", flush=True)
        if geometry_only:
            print("Lean verified the surface inequality conditional on SignedWordBudget.", flush=True)
            return
    plugins=[]
    for name in ["Frozen16Compute","Frozen16Coverage","Frozen16Symmetry","Frozen16Transport"]:
        compile_lean(name,plugins,native=True)
        plugins.append(name)
    for name in ["Frozen16Proof","Frozen16Walk","Frozen16Norm","Frozen16Repair","Frozen16Energy"]:
        compile_lean(name,plugins)
    run(d,tc,env,args.workers)
    run_proof_groups(d,tc,env)
    def physical(tag):
        name = "Frozen16Physical"+str(tag)
        ns = "Frozen16Band"+str(tag)
        (d/(name+".lean")).write_text(f"import Frozen16Transport\nimport {ns}\nnamespace Frozen16\n"
            f"set_option maxRecDepth 32768 in\ntheorem allPhysical{tag} : allPhysicalRoots {tag} {ns}.rows=true := by native_decide\n"
            f"theorem edgeProof{tag} : checkEdges {tag}=true := by native_decide\nend Frozen16\n")
        compile_lean(name,plugins)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers,4)) as pool:
        list(pool.map(physical,[48,24,12,6]))
    compile_lean("Frozen16Assembly",plugins)
    compile_lean("Frozen16Certificate",plugins)
    print("Verified Frozen16Certificate.lean",flush=True)
    if args.surface:
        compile_lean("Frozen16LegacyWeights", plugins)
        for name in (
            "LegalCells","SurfaceRows","WeightGrids","RootRotation","BinPaths","DepthFamilies",
            "CentralWord","AllWords","SurfaceTheorem",
        ):
            compile_lean("Frozen16"+name,plugins)
        print("Verified Frozen16.filling_area_24",flush=True)

if __name__ == "__main__":
    main()
