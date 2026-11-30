"""Standalone exact checker for 24 equally spaced antipodal pairs.
Run with Python 3.11+, NumPy and SciPy. Every accepted norm bound is checked in integers.
"""
from fractions import Fraction
from math import ceil, pi

import numpy as np
from scipy.linalg import cho_solve, cholesky

P = 2048
CORE_SCALE = 32768
ACTION = Fraction(591454897,98304)
BUDGET = Fraction(5011729,512)
RATIO = Fraction(591454897,962251968)

# Final weight numerators in sorted weight_key order, restricted to cells of positive area.
WEIGHTS = (
    1161, 95882, 112835, 27671, 60331, 237681, 64078, -124063, -128101, -148612,
    -110634, -87441, -57083, -40465, -40387, 3403, 758909, 464079, 217977, 244918,
    102213, 116783, 522811, 402331, 249023, 293371, 164277, 95715, 63224, 13015,
    10468, -25446, -29611, -24061, -33997, -34054, 5413, 135599, 242908, 76669,
    -2149, 272984, 125160, 96045, 103349, 229686, 296341, 290537, 94423, 405764,
    390371, 206967, 92007, 377122, 200216, 94112, 83174, 72359, -8637, -25330,
    11550, -57758, -59928, 7055, -24955, -48157, -22983, -31192, -65052, 15117,
    10734, 7598, 14126, 33662, 176981, 260022, 234866, 50121, 257617, 362832,
    332060, 147765, 11333, 461612, 404658, 217470, 109216, 94413, 346383, 169899,
    71805, 61767, 74916, 68763, 8215, 4589, 41864, 44130, 43977, -39084,
    -4343, 9329, 23285, 20560, 18281, 17122, 17716, 159767, 117903, 56587,
    -15805, 77933, 183808, 140443, 106154, 86126, 181747, 274722, 242262, 219911,
    224036, 78740, 375340, 347016, 334962, 347636, 326025, 323615, 8816, -57330,
    23842, 114, -12243, -62192, -95415, 10749, 5541, -8129, -11964, -3691,
    -18433, 57814, 375885, 38887, 202080, 504628, 196699, 314248, 613779, 442220,
    724352, 999487, 281693, 247190, 945520, 541592, 274202, 1224458, 952044, 587553,
    352169, 58600, 266855, 131327, 131327, 122693, 32581, 168987, 256801, -11493,
    39341, 59762, 236992, 237078, 62389, -74059, 138631, 244269, 161529, 82499,
    116678, 228267, 231270, 220775, 191329, 64174, -20836, 44889, 50737, 27907,
    -23299, -10142, 32681, 31645, 60477, -75466, 113021, 125329, 111177, 65031,
    164229, 170047, 192182, 169133, 134870, 29721, 69814, 49258, 46325, 53299,
    9046, 131165, 64401, 45791, 100230, -17381, 58497, 82732, 54637, 29972,
    49651, 101598, 148613, 118809, 56603, 58330, 27867, 35118, 40743, 24908,
    -29179, 91007, 8467, 8467, 75189, -52666, 94322, 105769, 55483, 265260,
    324534, 7977295, 3640730, 7596742, 4180562, 2151843, 2766310, 2288963, 1139771, 1930713,
    1141311, 784363, 833192, 495392, -326494, 1157148, 445610, 248895, 1081647, 2004358,
    1172697, 1172697, 597692, 2147808, 1321577, 1323445, 730399, 529537, 897778, 318527,
    471357, 719551, 209728, 46190, 409782, 394130, 577593, 415200, 415200, 200838,
    313058, 691381, 835282, 545165, 545165, 253175, 238851, 612420, 205499, 350631,
    525692, 156347, -24513, 27817, 502255, 502255, 94796, 94796, -40074, 140586,
    100280, 249217, 326832, 84715, 84715, 1557, -34778, 294488, 378964, 103284,
    238637, 316698, 94653, 33504, 146030, 146030, 237389, 237389, -11851, 333033,
    227551, 91850, 273858, 181020, 74167, 120107, 266660, 266660, 190716, 190716,
    65863, 133072, 123869, 2621, 78320, 107015, 9165, -38039, 28089, 28089,
    75409, 75409, 32057, 135468, 108021, 13810, 109355, 86374, 33234, 99490,
    140799, 140799, 102989, 102989, 47221, 106066, 111839, 33804, 81219, 88403,
    12943, 52578, 28911, 28911, 43509, 43509, 38742, 120646, 81745, 35740,
    107885, 57507, -167, 66275, 102774, 102774, 59295, 59295, 19359, 101844,
    78848, 25822, 81228, 67298, 13089, 21645, 42020, 42020, 34970, 34970,
    21884, 96820, 29249, 84592, 73399, 106872, 106872,
)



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
    values = dict(zip(keys,WEIGHTS,strict=True))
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




def check_batch(table, rows, scale, real=None):
    """Construct diagonals in floating point and accept only exact integer Gram bounds."""
    size = rows.shape[1]
    divisor = scale if real is not None else 2*scale
    if real is None:
        real = np.zeros((size,size),dtype=np.int64)
    search_limit = 9783*divisor
    maximum = 0
    for offset in range(0,len(rows),180):
        batch = rows[offset:offset+180]
        imag = -skew_matrices(table,batch)*(scale//P)
        matrix = real + 1j*imag
        vectors = seeds(len(batch),size)
        pending = np.arange(len(batch))
        initial = np.zeros((len(batch),size),dtype=np.int64)
        for sweeps in (18,75,150):
            if not len(pending):
                break
            indices = pending
            vectors[indices] = phase_iteration(matrix[indices]/scale,vectors[indices],sweeps)
            product = vectors[indices].conj()*(matrix[indices]@vectors[indices])
            diagonal = np.maximum(0,np.ceil(product.sum(axis=2).real)).astype(np.int64)
            initial[indices] = diagonal
            failed = []
            for j,d in zip(indices,diagonal):
                pad = (search_limit-int(d.sum()))//size
                if pad >= 1:
                    try:
                        accepted = exact_gram(real,imag[j],d+pad,.8)
                    except np.linalg.LinAlgError:
                        accepted = False
                    if accepted:
                        maximum = max(maximum,int((d+pad).sum()))
                        continue
                failed.append(j)
            pending = np.asarray(failed,dtype=int)
        for j in pending:
            d = tighten_diagonal(matrix[j]/scale,initial[j]/scale,sm=.00025)
            d = np.ceil(d*scale).astype(np.int64)
            d += max(0,ceil(3.-np.linalg.eigvalsh(np.diag(d)-matrix[j])[0]))
            for pad in (0,2,6,16,64,256,1024):
                proposal = d+pad
                if exact_gram(real,imag[j],proposal,.8+pad/2):
                    maximum = max(maximum,int(proposal.sum()))
                    break
            else:
                raise AssertionError("No exact diagonal certificate found")
        assert Fraction(maximum,divisor) <= BUDGET, (offset,Fraction(maximum,divisor))
    return Fraction(maximum,divisor)



def verify():
    tables = weight_tables()
    same,allowance = core_blocks(tables[12])
    # Each family check is ordinary 24-anchor Gram arithmetic except for the
    # central parity blocks, which use the certified mixed-block allowance.
    families = [
        (tables[48], [(24,48,2,r,r) for r in range(4)], None, True),
        (tables[24], [(24,24,1,2,2)], None, True),
        (tables[12], [(24,24,1,3,3,2),(24,24,1,4,5,2)], None, False),
        (same, [(12,12,1,r,r) for r in (3,4,5)], allowance, False),
    ]
    for table, runs, real, deduplicate in families:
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


def load_certificate(path):
    """Load a different frozen 397-weight certificate using this same layout."""
    import json
    from pathlib import Path

    global WEIGHTS, ACTION, BUDGET, RATIO
    data = json.loads(Path(path).read_text())
    if data["layout"] != "24-pair-interior-397" or len(data["weights"]) != 397:
        raise ValueError("Unsupported weight layout")
    if any(type(x) is not int for x in data["weights"]):
        raise ValueError("Expected integer weight numerators")
    WEIGHTS = data["weights"]
    ACTION = Fraction(data["action"])
    BUDGET = Fraction(data["budget"])
    RATIO = Fraction(data["ratio"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate",nargs="?",help="JSON certificate in the same weight layout")
    args = parser.parse_args()
    if args.certificate:
        load_certificate(args.certificate)
    verify()
