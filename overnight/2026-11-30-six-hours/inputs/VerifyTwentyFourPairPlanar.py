"""Exact planar refinement of VerifyTwentyFourPairWide.py. Run with Python, NumPy, and SciPy."""
from fractions import Fraction
import numpy as np
import VerifyTwentyFourPairWide as wide

BUDGET = Fraction(156521, 16)
SEARCH_BUDGET = Fraction(156527, 16)
PHASE_PAIRS = ((10, 21), (6, 23), (6, 20), (6, 9))

def positive_definite(matrix):
    """Sylvester's criterion with integer fraction-free elimination."""
    a = matrix.astype(object)
    previous = 1
    for i in range(len(a)):
        pivot = a[i, i]
        if pivot <= 0:
            return False
        block = pivot * a[i+1:, i+1:] - a[i+1:, i, None] * a[i, None, i+1:]
        a[i+1:, i+1:] = block // previous
        previous = pivot
    return True

def tight_gram(real, imag, scale, budget):
    """Find a diagonal numerically and check the exact integer matrix."""
    factor = 32
    hermitian = (real + 1j * imag) / scale
    guess = wide.base.tighten_diagonal(hermitian, np.abs(hermitian).sum(axis=1), sm=1.e-6)
    d = np.ceil(guess * (factor * scale)).astype(np.int64) + 2
    if d.sum() > 2 * (factor * scale) * budget:
        return False
    r = np.diag(d) - factor * real
    a = np.block([[r, factor * imag], [-factor * imag, r]])
    return positive_definite(a)

def certify_endpoint(real, imag, scale):
    if tight_gram(real, imag, scale, BUDGET):
        return
    # Each complex coordinate can be chosen on the unit circle by multilinearity.
    # Some quarter-turn has real part at least 1/sqrt(2) > 11/16.
    strength = 2
    for i, j in PHASE_PAIRS:
        for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rp, ip = real.copy(), imag.copy()
            rp[i, j] += strength * scale * a
            rp[j, i] += strength * scale * a
            ip[i, j] += strength * scale * b
            ip[j, i] -= strength * scale * b
            if not tight_gram(rp, ip, scale, BUDGET + Fraction(11, 16) * strength):
                break
        else:
            return
    raise AssertionError("unable to certify this endpoint")

def main():
    original = wide.base.check_family
    def check(real, imag, scale, budget, half_trace, **kwargs):
        assert budget == BUDGET
        diagonal = original(real, imag, scale, SEARCH_BUDGET, half_trace, **kwargs)
        multiplier = 2 if half_trace else 1
        excess = np.flatnonzero(diagonal.sum(axis=1) > int(BUDGET * scale * multiplier))
        for j in excess:
            assert half_trace and real.ndim == 2
            certify_endpoint(real, imag[j], scale)
    wide.base.check_family = check
    # Core mixed entries vanish exactly; the original verifier's tiny rounding
    # padding for the zero Fourier allowance can therefore be removed.
    original_allowance = wide.core_allowance()
    assert np.array_equal(original_allowance, 12 * np.eye(12, dtype=np.int64))
    old_deep = wide.weight_tables()[1]
    assert not np.any(old_deep[1::2, 2:10, 2:10])
    wide.core_allowance = lambda: np.zeros((12, 12), dtype=np.int64)
    wide.BUDGET = BUDGET
    wide.RATIO = wide.ACTION / BUDGET
    wide.verify()

if __name__ == "__main__":
    main()
