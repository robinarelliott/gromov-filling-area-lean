"""Serialize one filling-area certificate as integer data for the Lean checker."""
from fractions import Fraction
from pathlib import Path

import numpy as np


def write_certificate(destination: Path, weights, action: Fraction, budget: Fraction):
    pairs, bins, other = weights.shape
    if other != bins or pairs == 0 or bins % pairs or pairs % 2 or bins % 2:
        raise ValueError("Expected an even pair count dividing the even bin count")
    if weights.dtype.kind not in "iu" or action <= 0 or budget <= 0:
        raise ValueError("Expected signed integer weights and a positive action and budget")
    ticks = budget * 2048
    endpoint_sum = action * (2 * bins**2 * 2048)
    if ticks.denominator != 1 or endpoint_sum.denominator != 1:
        raise ValueError("The budget or boundary action is off the certificate lattice")
    destination.mkdir(parents=True, exist_ok=True)
    numbers = (pairs, bins, action.numerator, action.denominator, int(ticks))
    (destination / "parameters.txt").write_text("".join(f"{n}\n" for n in numbers))
    np.savetxt(destination / "weights.txt", weights.reshape(-1), fmt="%d")
