"""Fixed 24-pair endpoint refinement of VerifyTwentyFourPairInterior.

Run with Python 3.11, NumPy and SciPy. The inherited certificate supplies
the unchanged interior inequalities. This program checks every affected
profile family, plus the rational boundary action.
"""
from fractions import Fraction
from math import pi

import numpy as np
import VerifyTwentyFourPairInterior as interior

grid = interior.grid
N = grid.N
P = interior.P
BUDGET = interior.BUDGET
INCREMENT = Fraction(421801, 393216)
RATIO = Fraction(2366241389, 3849007872)

# Integer increments in units of 1/P. For each resolution, orbit indices
# are assigned at their first occurrence in lexicographic order (d, a, b).
COEFFICIENTS = (
    -9963, -1101, 5148, -3392, -2855, -1405, 1755, 11249, -4349, 318, -6670, -10375,
    -16438, -8366, 0, 3376, 2655, 3896, 9101, 0, 0, 2126, 7829, 1690,
    287, 0, -10826, 3168, 915, 2040, 3621, 0, -2400, 0, 0, 1050,
    -2854, 0, 2785, 619, 2256, -928, 3037, -1343, -3213, -11264, -4707, 0,
    0, -2605, 4897, 11096, 1263, 784, 897, 1241, 1555, -2391, 0, 0,
    0, 0, 26378, 0, 0, -13286, -6669, 0, 0, 0, 5613, 0,
    -14853, 26378, 16862, 0, -350, -26378, 0, 9882, -4883, 0, 0, 7611,
    -14603, -8670, -602, -20709, -11380, -7557, 0, 13350, 0, -5153, 1841, 0,
    -12026, -26378, 26378, 10112, 13597, 9127, 0, 274, 1293, 0, 0, 7604,
    0, -13638, -13638, 7280, 19150, 0, 0, 0, 8864, 0, 0, 421,
    0, 6896, 747, 0, 0, 10722, 0, 0, 0, 391, -63, 0,
    0, 0, 4728, 0, 0, 3076, 0, 0, 1843, 0, 0, 7674,
    -5027, 0, 0, 2220, 2309, 12105, 0, -11853, 3828, 0, -7361, 0,
    -6702, 4423, 4340, 868, 740, 0, 0, 0, 11790, -1167, 0, 0,
    0, -135, 0, 0, 129, 8599, 0, 0, 0, -433, 0, 6030,
    -6930, -2648, -2758, 55, 0, 4823, 11579, 5532, 0, 0, -58, 0,
    0, 0, 0, 0, 0, 0, 14463, 4429, -3820, -3905, -26378, 0,
    0, 0, 0, 0, 0, 0, -4478, -6678, -6, 0, 1341, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1481, 1481, 0, 0,
    0, 0, 0, 0, 0, 5518, 3997, 7276, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 30, 30, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 182, 255, 563, 563, 0, 0,
    0, 0, 0, 0, 0, 0, 71, 0, 165, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 700, 777, 954, 1026, 0, 0,
    0, 0, 0, 0, 0, -1215, 61, 0, 0, 122, -268, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 139, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 525, 0, 0, 0,
    0, 0, 0, 662, 0,
)


def corrections():
    entries = iter(COEFFICIENTS)
    result = []
    for resolution, lower, upper in ((1, 2, 2), (2, 0, 2), (4, 0, 2)):
        bins = N * resolution
        table = np.zeros((N, bins, bins), dtype=np.int64)
        orbits = {}
        for gap in range(1, N):
            areas = grid.boundary_cells(bins, resolution * gap)
            for a, b in zip(*np.nonzero(areas)):
                depth = min(a, b, bins - 1 - a, bins - 1 - b)
                if lower <= depth <= upper:
                    key = grid.orbit(bins, gap, a, b)
                    if key not in orbits:
                        orbits[key] = next(entries)
                    table[gap, a, b] = orbits[key]
        result.append(table)
    assert next(entries, None) is None
    return result


def patched_tables(unit, half):
    """Apply the three corrections to compatible 24- and 48-bin tables."""
    du, dh, dq = corrections()
    unit = unit + du
    half = half + interior.repeat_cells(du) + dh
    quarter = interior.repeat_cells(half) + dq
    return unit, half, quarter


def weight_tables():
    _, _, unit, half, _ = interior.weight_tables()
    return patched_tables(unit, half)


def verify():
    _, _, old_unit, old_half, near = interior.weight_tables()
    unit, half, quarter = patched_tables(old_unit, old_half)
    twice_action = sum(
        (N - d) * int((grid.boundary_cells(4*N, 4*d) * quarter[d]).sum())
        for d in range(1, N)
    )
    action = Fraction(twice_action, 2 * (4*N)**2 * P)
    assert action == interior.ACTION + INCREMENT
    assert action / BUDGET == RATIO

    # Depths 0,1,2 on the 96-bin grid use quarter. Greater depths have
    # 48-bin minimum at least 1. With minimum 1 or 2, half suffices.
    # At 48-bin minimum 3, the inherited near corrections may be active.
    # Their patterns are constant on the inherited transition classes;
    # the new unit-grid contribution depends only on the fixed parent.
    # From 48-bin minimum 4 onwards, just the 24-bin depth-2 correction
    # can remain. Above that, every coefficient equals the old one.
    interior.check_profiles(quarter, grid.band_representatives(quarter, 4, 0), P)
    interior.check_profiles(half, grid.band_representatives(half, 2, 1), P)
    interior.check_profiles(half, interior.transition_profiles(near), P)
    interior.check_profiles(unit, grid.band_representatives(unit, 1, 2), P)
    print(f"Area >= ({RATIO}) * pi^2 = {float(RATIO)*pi*pi:.12f}...")


if __name__ == "__main__":
    verify()
