"""Standalone exact checker for 24 equally spaced antipodal pairs.
Run with Python 3.11+, NumPy and SciPy. Every accepted norm bound is checked in integers.
"""
from base64 import b64decode
from fractions import Fraction
from math import ceil, pi

import numpy as np
from scipy.linalg import cho_solve, cholesky

P = 2048
CORE_SCALE = 32768
ACTION = Fraction(591218945, 98304)
BUDGET = Fraction(40080455, 4096)
RATIO = Fraction(118243789, 192386184)
MANTISSAS = (
    8184, 8388, 8663, 8870, 8981, 9240, 9543, 9972,
    10097, 10446, 10741, 10910, 11512, 11857, 12231, 12626,
    13222, 13468, 13912, 14300, 14469, 14677, 14898, 15525,
    15738, 16145,
)
SLOT_MAP = (
    171, 173, 121, 150, 203, 157, 180, 187,
    165, 136, 247, 228, 199, 205, 173, 233,
    223, 214, 191, 169, 90, 88, 116, 131,
    181, 161, 19, 208, 212, 221, 197, 220,
    196, 142, 109, 194, 207, 144, 220, 217,
    218, 190, 178, 164, 187, 210, 200, 216,
    231, 215, 240, 227, 246, 258, 256, 235,
    266, 239, 335, 305, 334, 312, 287, 297,
    290, 263, 282, 248, 250, 263, 261, 284,
    264, 269, 252, 232, 195, 225, 237, 245,
)
SELECTORS = b64decode(
    "AAECAwQFVlZXUVhTWVkKCwwNDgEPEA0REhMFFBVmUmZnZxgEGRobBhMOBBEcExAdHhMf"
    "IBMIBWRSFVNTZnFyUlUUFBQUFyMkBCUbJicHFQsQDA4TKBIZBRkFGgkhIWdkFRYiIiIi"
    "KSoDZCsjLA4IIy0NLi4rHygnKC8vUyIaZFVjFRplZGpyAx8JHjAgMTIzNDUcDTY3LTg2"
    "OSgDGxgYBhcSJGQJAwQEA2kYDSkrKi4EDCMDZiElAmZlFxcFVQEGAQUSEiASGBcFISEl"
    "FRgFIQByAwgDAiUAByoDAwIXCRZSExQUGXUTDiUbLzo7PD0+P0BBQkFDRDB/RTMNRkdI"
    "SDk+SUk0D0oxSzRMIU0QTk1NHjFPRDc3JAQyTCgPKWYCMDATE1ksAA0vCAgaZxEfAAQx"
    "ExcHBwQEZC8uEy0jGSobGyMjBRgGGisOFVkCAhkZFxgOFA4IFwAsLA4OIQ4BFysIFCUC"
    "AiEhFyorFw4DagUAAAMDIg4rFisFFCIhIRcXIgACCBkODg=="
)
# Nearest integers to 8198 sin(pi d / 24) for d = 1, 3, ..., 11.
ODD = (1070, 3137, 4991, 6504, 7574, 8128)
def orbit(bins, gap, a, b):
    ca, cb = bins-1-a, bins-1-b
    return min((gap,a,b),(gap,b,a),(gap,ca,cb),(gap,cb,ca),
               (24-gap,b,ca),(24-gap,ca,b),(24-gap,cb,a),(24-gap,a,cb))


def weight_key(gap, a, b):
    depth = min(a,b,47-a,47-b)
    short = min(gap,24-gap)
    if depth<3 or (depth==3 and short<=4):
        bins = 48
    elif depth<6:
        bins = 24
    else:
        bins = 12
    if bins==12 and short%2 and depth>=12:
        return (bins,short,-1,-1)
    width = 48//bins
    return (bins,)+orbit(bins,gap,a//width,b//width)


def boundary_cells(gap):
    # Twice the cell areas inside the pair's boundary parallelogram.
    i,j = np.indices((48,48))
    corners = sum(((abs(i+a-j-b)<=2*gap) &
                   (abs(i+a+j+b-48)<=48-2*gap)).astype(int)
                  for a in (0,1) for b in (0,1))
    return np.maximum(0,corners-2)


def weight_tables():
    entries = [(d,a,b,weight_key(d,a,b),int(boundary[a,b]))
               for d in range(1,24) for boundary in [boundary_cells(d)]
               for a,b in zip(*np.nonzero(boundary))]
    keys = sorted({key for _,_,_,key,_ in entries})
    indexed = [key for key in keys if key[2] >= 0]
    assert len(keys) == 397 and len(indexed) == 391 and max(SELECTORS) < 160
    assert len(MANTISSAS) == 26 and len(SLOT_MAP) == 80
    values = {}
    for key, byte in zip(indexed, SELECTORS, strict=True):
        exponent, index = divmod(SLOT_MAP[byte % 80], len(MANTISSAS))
        magnitude = round(MANTISSAS[index] * Fraction(2)**(exponent - 3))
        values[key] = magnitude if byte < 80 else -magnitude
    for d, value in zip(range(1, 12, 2), ODD, strict=True):
        values[12, d, -1, -1] = value
    tables = {n:np.zeros((24,n,n),dtype=np.int64) for n in (12,24,48)}
    by_cell = {}
    twice_action = 0
    for d,a,b,key,area in entries:
        value = values[key]
        twice_action += (24-d)*area*value
        depth = min(a,b,47-a,47-b)
        for bins,threshold in ((48,0),(24,4),(12,6)):
            if depth>=threshold:
                cell = (bins,d,a*bins//48,b*bins//48)
                assert by_cell.setdefault(cell,value)==value
                tables[bins][cell[1:]] = value
    assert Fraction(twice_action,2*48**2*P) == ACTION
    assert ACTION/BUDGET == RATIO
    return tables


def core_blocks(coarse):
    # Even gaps use the same 12-coordinate matrix on each parity of anchors.
    # Odd-gap weights in the central band depend only on the gap.
    same = coarse[::2]
    cross = np.zeros((12,12),dtype=np.int64)
    for i in range(12):
        for j in range(12):
            d = 2*j+1-2*i
            gain = coarse[abs(d),5,5]
            supported = boundary_cells(abs(d)).reshape(12,4,12,4).sum(axis=(1,3))>0
            assert np.all(coarse[abs(d),3:9,3:9][supported[3:9,3:9]]==gain)
            cross[i,j] = np.sign(d)*gain*(CORE_SCALE//P)
    left,singular,_ = np.linalg.svd(cross)
    allowance = np.rint((left*singular)@left.T).astype(np.int64) + 8*np.eye(12,dtype=np.int64)
    # Multiplying the odd complex coordinates by i makes the off-block real.
    matrix = np.block([[allowance,cross],[cross.T,allowance]])
    minor = matrix.astype(object)
    previous = 1
    while len(minor):
        pivot = minor[0,0]
        assert pivot>0
        minor = (pivot*minor[1:,1:]-np.outer(minor[1:,0],minor[0,1:]))//previous
        previous = pivot
    return same,allowance


def canonical(rows, bins):
    """Select lexicographic minima under signed rotations and reversal."""
    size = rows.shape[1]
    twice = np.concatenate((rows, bins-1-rows),axis=1)
    keep = np.ones(len(rows),dtype=bool)
    positions = np.arange(size)
    for step in (1,-1):
        for shift in range(2*size):
            if step==1 and shift==0:
                continue
            indices = np.flatnonzero(keep & (twice[:,shift]==rows[:,0]))
            if len(indices):
                columns = (shift+step*positions)%(2*size)
                difference = twice[indices[:,None],columns]-rows[indices]
                first = np.argmax(difference!=0,axis=1)
                keep[indices[difference[np.arange(len(indices)),first]<0]] = False
    return rows[keep]


def profiles(size, bins, step, least, root, width=1):
    """Root an integer walk, and retain only which width-cell each step enters."""
    finish = bins-1-root
    def extend(rows, lower, upper):
        j = rows.shape[1]
        if j==size:
            yield canonical(rows,bins//width)
            return
        left = np.maximum(np.maximum(least,lower-step),finish-step*(size-j))
        right = np.minimum(np.minimum(bins-1-least,upper+step),finish+step*(size-j))
        parts, lows, highs = [], [], []
        for digit in range(int(left.min())//width,int(right.max())//width+1):
            a = np.maximum(left,width*digit)
            b = np.minimum(right,width*(digit+1)-1)
            use = np.flatnonzero(a<=b)
            if len(use):
                parts.append(np.column_stack((rows[use],np.full(len(use),digit,dtype=np.int8))))
                lows.append(a[use])
                highs.append(b[use])
        if parts:
            children = np.concatenate(parts)
            low,high = np.concatenate(lows),np.concatenate(highs)
            for start in range(0,len(children),16000):
                sl = slice(start,start+16000)
                yield from extend(children[sl],low[sl],high[sl])
    initial = np.array([root],dtype=np.int8)
    yield from extend(initial[:,None]//width,initial,initial)


def skew_matrices(table, profiles):
    size = profiles.shape[1]
    i, j = np.triu_indices(size, 1)
    matrices = np.zeros((len(profiles), size, size), dtype=np.int64)
    matrices[:, i, j] = table[j - i, profiles[:, i], profiles[:, j]]
    matrices[:, j, i] = -matrices[:, i, j]
    return matrices



def exact_gram(real, imaginary, diagonal, padding):
    # This is the realification of diag(diagonal) - (real + i*imaginary).
    size = len(diagonal)
    k = np.empty((2*size, 2*size), dtype=np.int64)
    r = np.diag(diagonal) - real
    k[:size, :size] = k[size:, size:] = r
    k[:size, size:] = imaginary
    k[size:, :size] = -imaginary
    factor_scale = 26000 if size == 12 else 40000
    factor = np.rint(np.linalg.cholesky(k - padding * np.eye(2*size))
                     * factor_scale).astype(np.int64)
    largest = int(np.max(np.abs(factor)))
    assert 2*size*largest**2 < 2**62
    row_squares = int(np.max((factor*factor).sum(axis=1)))
    bound = row_squares + factor_scale**2 * int(np.max(np.abs(k)))
    assert 2*size*bound < 2**62
    remainder = factor_scale**2 * k - factor @ factor.T
    return np.all(2*np.diag(remainder) >= np.abs(remainder).sum(axis=1))


def seeds(count, size):
    rank = 3
    angles = pi*np.arange(size)[:, None] * (1 + 2*np.arange(rank)[None, :])/size
    return np.broadcast_to(np.exp(1j*angles)/np.sqrt(rank),
                           (count, size, rank)).copy()


def phase_iteration(matrices, z, sweeps):
    size = matrices.shape[1]
    diagonal = np.diagonal(matrices, axis1=1, axis2=2)
    for step in range(sweeps):
        order = range(size) if step % 2 == 0 else reversed(range(size))
        for i in order:
            v = np.einsum("bj,bjr->br", matrices[:, i, :], z)
            v -= diagonal[:, i, None] * z[:, i, :]
            norms = np.linalg.norm(v, axis=1)
            z[:, i, :] = np.where(norms[:, None] > 1e-12,
                                   v/np.maximum(norms[:, None], 1e-12), z[:, i, :])
    return z


def tighten_diagonal(A,init,sm=.0018):
    dim=len(A);ii=np.arange(dim)
    Off=-A.copy()
    on=A.diagonal().real
    d=init.copy()
    Off[ii,ii]=d-on
    d+=max(0,1.-np.linalg.eigvalsh(Off)[0])
    for mu in (25.,5.,1.,.2,.04,.008,sm):
        for k in range(20):
            Off[ii,ii]=d-on
            L=cholesky(Off,lower=True,check_finite=False)
            Z=cho_solve((L,True),np.eye(dim),check_finite=False)
            gr=1-mu*Z.diagonal().real
            step=-np.linalg.solve(mu*(np.abs(Z)**2),gr)
            sl=gr@step
            if -sl<max(3e-9,mu*2e-6):break
            f=d.sum()-2*mu*np.log(L.diagonal().real).sum()
            a=1.
            for b in range(40):
                alt=d+a*step
                Off[ii,ii]=alt-on
                try:
                    L2=cholesky(Off,lower=True,check_finite=False)
                except np.linalg.LinAlgError:
                    a*=.5
                    continue
                f2=alt.sum()-2*mu*np.log(L2.diagonal().real).sum()
                if f2<=f+.025*a*sl:
                    d=alt
                    break
                a*=.5
            else:break
    return d




def schur_check(real, imag, diagonal):
    """Certify a batch by rounding each Schur complement down in matrix order."""
    size = diagonal.shape[1]
    eye = np.eye(size, dtype=np.int64)
    r = 16*(diagonal[:, :, None]*eye - real)
    s = -16*imag
    active = np.arange(len(diagonal))
    for n in range(size, 0, -1):
        pivot = r[:, 0, 0]
        keep = (pivot > 0) & (abs(r).max((1, 2)) < 2**30) & (abs(s).max((1, 2)) < 2**30)
        active, r, s, pivot = active[keep], r[keep], s[keep], pivot[keep]
        if not len(active) or n == 1:
            break
        x, y, p = r[:, 1:, 0, None], s[:, 1:, 0, None], pivot[:, None, None]
        # Round the upper triangle and reflect explicitly at half-integer ties.
        u = (x*x.transpose(0, 2, 1) + y*y.transpose(0, 2, 1) + p//2)//p
        v = (y*x.transpose(0, 2, 1) - x*y.transpose(0, 2, 1) + p//2)//p
        v = np.triu(v, 1)
        r = r[:, 1:, 1:] - u
        s = s[:, 1:, 1:] - (v - v.transpose(0, 2, 1))
        j = np.arange(n-1)
        r[:, j, j] -= n-1
    ok = np.zeros(len(diagonal), dtype=bool)
    ok[active] = True
    return ok


def check_batch(table, rows, scale, real=None):
    n = rows.shape[1]
    cap = int(BUDGET*scale*(2 if real is None else 1))
    if real is None:
        real = np.zeros((n, n), dtype=np.int64)
    for offset in range(0, len(rows), 160):
        batch = rows[offset:offset+160]
        imag = -skew_matrices(table, batch)*(scale//P)
        matrix = real + 1j*imag
        vectors = seeds(len(batch), n)
        pending = np.arange(len(batch))
        for sweeps in (8, 32, 96):
            if not len(pending):
                break
            vectors[pending] = phase_iteration(matrix[pending]/scale, vectors[pending], sweeps)
            weights = (vectors[pending].conj()*(matrix[pending] @ vectors[pending])).real
            diagonal = np.ceil(weights.sum(axis=2)).astype(np.int64)
            diagonal += ((cap - diagonal.sum(axis=1))//n)[:, None]
            assert np.all(diagonal.sum(axis=1) <= cap)
            assert max(abs(real).max(), abs(imag).max(), abs(diagonal).max()) < 2**37
            ok = schur_check(real, imag[pending], diagonal)
            pending = pending[~ok]
        for i in pending:
            # Refine the proposal if the exact rounded Schur test was inconclusive.
            guess = (vectors[i].conj()*(matrix[i] @ vectors[i])).real.sum(axis=1)
            diagonal = np.ceil(scale*tighten_diagonal(matrix[i]/scale, guess/scale, sm=.00003)).astype(np.int64)
            diagonal += (cap - int(diagonal.sum()))//n
            assert int(diagonal.sum()) <= cap
            assert exact_gram(real, imag[i], diagonal, .1), batch[i]
def verify():
    tables = weight_tables()
    same,allowance = core_blocks(tables[12])
    # Each family check is ordinary 24-anchor Gram arithmetic except for the
    # central parity blocks, which use the certified mixed-block allowance.
    families = [
        (tables[48], [(24,48,2,r,r) for r in range(4)], None, True),
        (tables[24], [(24,24,1,2,2)], None, True),
        (tables[12], [(24,24,1,3,3,2),(24,24,1,4,4,2),(24,24,1,4,5,2)], None, False),
        (same, [(12,12,1,r,r) for r in (3,4,5)], allowance, False),
    ]
    for table, runs, real, deduplicate in reversed(families):
        seen = set()
        count = 0
        # A short exact signature suffices when many fine profiles give the
        # same matrix. Give equal coefficients the same integer identifier.
        ids = np.unique(table,return_inverse=True)[1].reshape(table.shape)
        ids = ids.astype(np.uint16)
        for args in runs:
            size = args[0]
            i,j = np.triu_indices(size,1)
            for rows in profiles(*args):
                if deduplicate and len(rows):
                    signature = ids[j-i,rows[:,i],rows[:,j]]
                    keep = []
                    for index,keyrow in enumerate(signature):
                        key = keyrow.tobytes()
                        if key not in seen:
                            seen.add(key)
                            keep.append(index)
                    rows = rows[keep]
                if len(rows):
                    check_batch(table,rows,CORE_SCALE if real is not None else P,real)
                    count += len(rows)
        print(f"Checked {count} matrices.",flush=True)
    print(f"Area >= ({RATIO}) * pi^2 = {float(RATIO)*pi*pi:.12f}...")



if __name__ == "__main__":
    verify()
