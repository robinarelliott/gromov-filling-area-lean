"""Export the published 96-pair weights for the shared Lean surface proof."""
import argparse
from contextlib import chdir
from fractions import Fraction
import hashlib
import json
import subprocess
from types import SimpleNamespace
from pathlib import Path
import sys

import numpy as np

from CertificateInput import write_certificate
from Generate96Norm import generate_outer, generate_kernel, generate_profile_batch, write_proofs

WINNER = Path("dualdepth96/frontload/proof-scan-00128.json")
CERTIFICATES = {
    WINNER: "c2c806a7b9943577f1bc7c8e8e5a6040efbf7f7a04377dadda07b6f2b8630ac1",
    Path("dualdepth96/parent48.json"): "5fc1d58cbdb6740f9008ef9169b5d08f21458c7c19b27cab24580d3539ed61d3",
    Path("correct48d3/parent24.json"): "72895cb70e7429ec1152299ea002d70a7d19ec3509f1d323b1f975f34c002068",
}


def generate(replay, destination, start=0, count=1):
    replay, destination = replay.resolve(), destination.resolve()
    for name, digest in CERTIFICATES.items():
        if hashlib.sha256((replay / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"The archived coefficients differ at {name}")
    stems = ("fringe48-q1-c550000", "fringe96-q1-c900000")
    if any(not (replay / "words" / (stem + ".complete")).is_file() for stem in stems):
        subprocess.run([sys.executable, "-B", "prepare_replay.py", "--family", "dualdepth96", "--audit-lists"],
                       cwd=replay, check=True)
    sys.path.insert(0, str(replay))
    with chdir(replay):
        from dualdepth96 import Model
        from replay96 import reconstruct
        from geometry_check import vertical

        document = json.loads((replay / WINNER).read_bytes())
        model = Model(SimpleNamespace(output="dualdepth96"))
        table, half, charges = reconstruct(model, document)
        budget = 2 * Fraction(document["budget"])
    if table.shape != (96, 96, 96) or table.dtype.kind not in "iu":
        raise ValueError("Expected an integer table indexed by antipodal gap and two bins.")
    action = vertical(table, np.arange(97))
    if (action, budget) != (Fraction(2395288871, 98304), Fraction(627593, 16)):
        raise ValueError("Published action or budget mismatch.")
    write_certificate(destination, table, action, budget)
    generate_outer(destination, table, budget)
    generate_kernel(destination, document)
    generate_profile_batch(destination, model, table, half, charges, budget, start, count)
    write_proofs(destination)
    return action, budget


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--profile-start", type=int, default=0)
    parser.add_argument("--profile-count", type=int, default=1, help="Rows per interior list in the generated Lean batch")
    args = parser.parse_args()
    action, budget = generate(args.replay.resolve(), args.destination.resolve(), args.profile_start, args.profile_count)
    print(f"Exported 96-pair weights. Action {action}, budget {budget}, ratio {action/budget}.")
