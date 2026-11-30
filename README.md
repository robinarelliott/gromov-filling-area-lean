# Filling-area verification supplement

The 24-pair area theorem is fully verified in Lean. The 96-pair area theorem is conditional in Lean on the interior norm obligations. The manuscript's Python/C++ replay verifies the full 96-pair bound.

## Run the included code

Use Lean 4.29.0 and a built checkout of lowrank/gromov-filling-lower-bound at d63b2618df02cb9c8bee04d6612b5241079949c9. Set FILLING_PROJECT to that directory. From artifacts/lean-frozen16/ run one of the following commands.

    bash verify.sh 24
    bash verify.sh 96

The second command regenerates the witnesses. A fresh manuscript replay needs Python 3.11, NumPy, SciPy, Clarabel, a C++17 compiler and roughly 7 GiB for the word lists. To replay the included 96-pair integers immediately with Python, Lean and the pinned project, run the following command in the same directory.

    FILLING_NORM_DATA=../../data96 bash verify.sh 96

See artifacts/lean-frozen16/README.md for the exact scope of each theorem. data96/ contains the integer inputs and three inspectable generated Lean files. Both the from-data and regeneration commands construct the three Lean files from the shipped Python templates. The manuscript's original replay archive and transcript are under overnight/2026-11-30-six-hours/.
