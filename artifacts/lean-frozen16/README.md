# Lean verification for the 24- and 96-pair filling-area bounds

Both certificates use the same Lean source for the surface argument. The theorem `Frozen16.filling_area_of_signed_certificate` takes a signed norm bound for the supplied weights. Lean computes the boundary action, proves the absolute row estimate on the surface and divides by the norm budget. The theorem covers compact connected Riemannian fillings of either orientability. [Shared theorem](riemannian/Frozen16RiemannianArea.lean) · [Signed norm obligation](Frozen16FineWordBudget.lean) · [Paired manuscript](../TwentyFourAndNinetySixPairFillingArea.tex)

| Antipodal pairs | Distance bins | Area lower bound | Verification |
|---:|---:|---|---|
| 24 | 48 | `(587145653/955302768)π²` ≈ 6.066030 | Lean proves the signed norm bound and the unconditional surface theorem `Frozen16.filling_area_24`. |
| 96 | 96 | `(2395288871/3855931392)π²` ≈ 6.130958 | Lean checks the boundary action, all endpoint words, the rounded parity coupling and selected interior profiles. The surface theorem assumes the remaining interior bounds. The manuscript supplies the full Python/C++ norm replay. |

The 96-pair norm proof uses a different 24-pair table, a 48-pair intermediate certificate, and a Fourier coupling between two parity blocks. Its last layer includes 38,717,504 full-word and 3,311,191 parity-word checks. Completing the coverage of the interior profile lists and the inherited bounds would discharge the remaining Lean hypothesis. [Norm argument and replay instructions](../TwentyFourAndNinetySixPairFillingArea.tex)

## Run the shared proof with either certificate

From this directory, choose the pair count. The launcher generates fresh certificate data, invokes Lean, and prints the build directory. With 24 pairs it also generates the diagonal witnesses and checks the unconditional area theorem. With 96 pairs it generates and compiles the norm proofs described below as well as the conditional surface theorem.

```sh
bash verify.sh 24
bash verify.sh 96
```

Pass the pinned Lean project and an empty build directory as optional second and third arguments. The launcher looks for the pinned project under `~/math/gromov-filling-lower-bound` or uses the prepared checkout on this laptop. You can set `FILLING_PROJECT`, `FILLING_REPLAY` or `PYTHON` to select another checkout, replay directory or interpreter. It can use locally cached Python dependencies via `uv`.

Both generators produce two plain-text files. `parameters.txt` contains five natural numbers in order: pair count, bin count, action numerator, action denominator and norm budget in units of 1/2048. `weights.txt` contains one signed integer per line in gap-major order, then first bin, then second bin. Lean derives the spacing, the rational area coefficient, and the expected endpoint sum from these numbers. It independently sums the endpoint contributions of the actual table. [Input reader](FillingGridNumbers.lean) · [Table reader](FillingCertificateInput.lean) · [Endpoint sum](Frozen16BoundaryTrapezoids.lean)

The 96-pair generator uses the manuscript's prepared replay directory. For a fresh extraction, the launcher prepares the profile lists (about 7 GiB) before exporting weights. The frozen coefficients are identified by SHA-256 in the generator. To reproduce the external norm checks including the ancestors, run `python3.11 replay_certificate.py --baseline --workers 4` there. For 24 pairs the full Lean command below also discharges the norm hypothesis. [24-pair generator](Generate24.py) · [96-pair generator](Generate96.py) · [Replay archive](../../overnight/2026-11-30-six-hours/filling-area-replay.zip)

## What the 96-pair generator proves

* **Every word reaching bin 0 or bin 95.** After rotation and reflection, a legal word starting at zero moves from 0 to 95 in 96 steps. Exactly one step is flat. Python proposes 96 integer diagonals. Lean reconstructs each matrix from the actual surface weights, checks its trace and Schur pivots, and proves that the bound transports to an endpoint at any anchor. [Generator](Generate96Norm.py) · [Matrix test](FillingDirectNorm.lean) · [Classification](Filling96Outer.lean) · [Rotation](Filling96Rotations.lean)
* **The rounded coupling.** The two parities, 48 positions per parity and three active gates give 288 slots. Python exports the two integer tables from the archived factors. Lean checks that the resulting symmetric 288-by-288 matrix is positive semidefinite, including the diagonal allowance of 24 already in the replay. It proves that assigning an active gate or a zero amplitude at each anchor preserves positivity. Whenever the resulting cross block agrees with the actual fine weights, the two charged 48-coordinate norm bounds imply the full bound. [Kernel](Filling96Kernel.lean) · [Parity argument](Filling96Parity.lean)
* **Interior batches.** By default the generator also exports the first row from each of three direct and three parity lists. Lean proves a signed norm bound for each supplied direct word and a charged bound for each supplied parity word. To check a different slice, add `--profile-start INDEX --profile-count COUNT` to `RunVerification.py --pairs 96 PROJECT EMPTY_BUILD_DIR`. The slice applies independently to each list, stopping at its end. Witness generation uses floating point to propose the diagonals. The decisive inequalities use Lean integers. [Profile checker](Filling96Profiles.lean)

The distribution includes the small generated 96-pair integer inputs in `data96/`. From this directory, run `FILLING_NORM_DATA=../../data96 bash verify.sh 96` to replay those inputs with Lean. This path uses Python’s standard library and skips regenerating the manuscript’s large word lists.

The generated proofs are in the build directory as `Generated96Outer.lean`, `Generated96Kernel.lean` and `Generated96Profiles.lean`. The remaining hypothesis quantifies over interior words. Each needs a direct bound or a matching cross block and two charged parity bounds. The full 96-pair area bound currently uses the external replay for exhaustive interior coverage and inheritance. [Exact Lean reduction](Filling96Certificate.lean)

## Reproduce the complete 24-pair Lean proof

Use Lean 4.29.0, its C compiler `leanc`, Python with NumPy, and the `lowrank/gromov-filling-lower-bound` checkout at commit `d63b2618df02cb9c8bee04d6612b5241079949c9`. The runner builds the geometric dependencies, generates the integer witnesses, checks all 601,475 matrices, and compiles the final surface theorem. Pass an empty build directory. The Python verifier from Appendix B belongs one directory above this folder. [Pinned surface library](https://github.com/lowrank/gromov-filling-lower-bound/tree/d63b2618df02cb9c8bee04d6612b5241079949c9) · [Runner](RunVerification.py)

```sh
python3.11 -B RunVerification.py --surface \
  /path/to/gromov-filling-lower-bound "$(mktemp -d)" --workers 4
```

The final module prints its axiom dependencies and rejects an admitted proof. The finite checks use Lean's native compiler through `native_decide`. In the unified Lean 4.29.0 replay, all 601,475 matrix checks passed. Regenerating the four witness files from the packaged Python sources reproduced the checked inputs byte for byte. The numerical certificate can also be replayed separately on Lean 4.33.1 with a matching Mathlib project.

```sh
python3.11 -B RunVerification.py \
  "$HOME/open-math-agents/.oma/formal-conjectures" \
  "$(mktemp -d)" --workers 4
```

## How the shared proof specializes to 24 pairs

Lean proves the lower integral inequality on a compact Riemannian surface of either orientability from the 24 prescribed antipodal distances. The theorem bounds the sum of the Jacobian integrals for the actual clipped maps below by twice the boundary action, since the sum counts every pair twice. The signed boundary integrals, with that double counting removed, sum to **(587145653/98304)π²**. [Surface theorem](riemannian/Frozen16RiemannianBoundary.lean) · [Exact integral](Frozen16BoundaryIntegral.lean) · [Geometry replay](riemannian/verify.sh)

For each projected pair, the anchor distances force the values at the grid endpoints. The coordinate is 1-Lipschitz and the two endpoint heights differ by the full grid step, which forces linear interpolation. Clipping at integer thresholds preserves linearity on each cell. Integrating and summing recovers the certificate numerator. [Interpolation proof](Frozen16AnchorInterpolation.lean) · [Endpoint sum](Frozen16BoundaryTrapezoids.lean)

For the upper inequality, Lean now constructs a legal 48-bin word at every surface point. At integer heights it chooses the neighboring cell toward the center, with opposite choices at antipodal copies of the center. This preserves the two-bin step limit, including the closing step. A clipped coordinate at a grid threshold attains an extremum, so its derivative vanishes wherever that derivative exists. At a common differentiability point the sum of 1,152 absolute chart determinants is exactly the sum of the 24 absolute weighted row determinants, with weights in units of 1/2048. [Physical profiles](Frozen16PhysicalProfile.lean) · [Clipped derivatives](Frozen16CellDifferentials.lean) · [Chart determinant identity](Frozen16ChartRows.lean)

The real covectors of the cell maps lie in the unit disk simultaneously almost everywhere for Riemannian surface area. In an orthonormal tangent basis the sum of the intrinsic Jacobians equals the sum of the absolute row determinants. Integrating combines the pointwise estimate with the boundary action. [Disk bound](riemannian/Frozen16RiemannianRegular.lean) · [Intrinsic upper bound](riemannian/Frozen16RiemannianUpper.lean)

To apply the matrices to an arbitrary legal word, extend it by its antipodal complement and rotate to a minimum. At minimum depths 0–3 the verifier uses the 48-bin grid. At depths 4–5 it uses 24 bins. At depths 6–11 the unit-grid word supplies a lift to 12 bins. Clamping unit labels to [5,18] in the root-4-or-5 case preserves their coarse labels and their antipodal closure. At depths 12 and above, the two parity words have independent roots. Their off-diagonal blocks reproduce the coupling matrix in the original order. This proves `FineWordBudget` for every legal word. [Rotation](Frozen16RootRotation.lean) · [Depth cases](Frozen16DepthFamilies.lean) · [Parity blocks](Frozen16CentralWord.lean) · [All-word theorem](Frozen16AllWords.lean)

## What Lean checks

| Family | Local matrices |
|---|---:|
| 48-bin profiles | 28,260 |
| 24-bin profiles | 24,155 |
| 12-bin profiles admitting a unit-grid lift | 544,419 |
| Central parity profiles | 4,641 |
| **Total** | **601,475** |

- `Frozen16Compute` reconstructs the coefficient table from the sixteen knots and the selector data. `Frozen16Proof.pivots_sound` proves the integer Schur test over the reals, including the rounding loss at every step. Lean checks the budget, symmetry and pivots for each diagonal supplied by Python. The Lean test uses symmetric real block matrices and arbitrary-precision integers. [Decoder and test](Frozen16Compute.lean) · [Schur proof](Frozen16Proof.lean)
- `Frozen16Walk.visit_sound` proves completeness of the interval walk for its stated root, bounds, step and closure. Lean checks that every rooted word maps to a checked representative, comparing whole matrix entries or exact word codes as appropriate. `verified_orbit` transports the estimate back to words related to these families by a signed rotation or reversal. [Walk](Frozen16Walk.lean) · [Profile theorem](Frozen16Certificate.lean)
- `occupied_cell_grids` checks the grid identities and the constant central odd-gap coefficients. `join_parities` proves the mixed determinant bound for two parity blocks in their original coordinate order. It accepts the two energy inequalities, so the two parity words may be rooted independently when establishing those inequalities. [Assembly](Frozen16Assembly.lean)
- The earlier rounded central allowance, here called `allowance`, changes under a signed cyclic shift. The corrected allowance has entries `q[abs(i-j)]` in integer units, with first row `[8204,7912,7094,5792,4096,2120,0,-2120,-4096,-5792,-7094,-7912]`. Lean proves signed invariance, positivity of the new coupling block and positive semidefiniteness of the old allowance minus the new one. Thus the original diagonals certify the repaired bound. The Python verifier in the manuscript uses the invariant allowance directly. [Repair proof](Frozen16Repair.lean)
- `area_from_integral_bounds` performs the final arithmetic on real integral bounds. The surface theorem also covers infinite total area by using the extended nonnegative reals. [Arithmetic](Frozen16Proof.lean) · [Surface theorem](riemannian/Frozen16RiemannianArea.lean) · [Manuscript](../TwentyFourPairFillingArea.tex)

The large finite computations use `native_decide`, which trusts Lean's native compiler. The runner compiles its plugins from the included Lean sources. Python proposes integer diagonals and packages rows. The final module prints its Lean axiom dependencies, including the native decisions. [Runner](RunVerification.py) · [Witness generator](GenerateFrozen16Witnesses.py)
