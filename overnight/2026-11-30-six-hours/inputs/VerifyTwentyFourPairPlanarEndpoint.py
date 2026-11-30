"""Exact planar refinement of the two outer half-bins of the 24-pair interior certificate."""
from fractions import Fraction
from math import pi

import numpy as np

import VerifyTwentyFourPairInterior as interior
from VerifyTwentyFourPairPlanar import tight_gram

INCREMENTS = (
    -994, -2856, 762, 3520, 3857, 0, 2052, 0, 946, 2464, 2892, -570, 359, 181, 845, 1375, 113, 329, 0, 368, 1196, -34, 63, -140, -199, 47, 86, -1, 35, -436, -2840, 90, 80, -26, -120, 0, 0, 0, 25, 0, 436, 7050, -94, 347, -15, -37, -15, -1584, 0, 1, -1, -29, -51, 6617, 0, 0, -27, 14, -252, 0, 0, -283, -3, -2, -26, 3717, 164, 129
)
ACTION = Fraction(591494927, 98304)
RATIO = Fraction(591494927, 962251968)


def verify():
    grid = interior.grid
    before = interior.weight_tables()[3]
    rows = np.vstack([grid.representatives(2, k) for k in (0, 1)])
    i, j = np.triu_indices(24, 1)
    keys = sorted({grid.orbit(48, gap, a, b) for row in rows
                   for gap, a, b in zip(j-i, row[i], row[j])
                   if min(a, b, 47-a, 47-b) <= 1})
    increments = dict(zip(keys, INCREMENTS, strict=True))
    after = before.copy()
    for gap in range(1, 24):
        for a in range(48):
            for b in range(48):
                after[gap, a, b] += increments.get(grid.orbit(48, gap, a, b), 0)

    twice_area = sum((24-gap) * int((grid.boundary_cells(48, 2*gap) * after[gap]).sum())
                     for gap in range(1, 24))
    assert Fraction(twice_area, 2*48**2*interior.P) == ACTION
    assert ACTION / interior.BUDGET == RATIO
    # The underlying interior certificate covers every profile with greater depth.
    interior.check_profiles(after, rows[1:], interior.P)
    h = -interior.base.skew_matrices(after, rows[:1])[0]
    # For x²+y²=1, max(|x|,|y|,3|x+y|/4,3|x-y|/4) >= 3/sqrt(10) > 15/16.
    # The eight shifted matrices cover the relative phase at anchors 8 and 14.
    directions = ((4,0),(-4,0),(0,4),(0,-4),(3,3),(-3,-3),(3,-3),(-3,3))
    for a, b in directions:
        r = np.zeros_like(h)
        v = h.copy()
        r[8, 14] = r[14, 8] = a * interior.P // 2
        v[8, 14] += b * interior.P // 2
        v[14, 8] -= b * interior.P // 2
        assert tight_gram(r, v, interior.P, interior.BUDGET + Fraction(15, 8))
    print(f"Checked {len(rows)} altered profiles. Area >= ({RATIO}) * pi^2 = {float(RATIO)*pi*pi:.12f}...")


if __name__ == "__main__":
    verify()
