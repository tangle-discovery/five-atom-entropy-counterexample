"""Search for a classical distribution on 4 bits violating BCWW (4.6): LHS > 0.

Random Dirichlet starts (some restricted to sparse supports) refined by
Nelder-Mead, then grid hill climbing on 1/N grids. NOTE: the unconstrained
Nelder-Mead stage reports garbage values at the simplex boundary (negative
weights); only the grid stage, which re-normalizes counts to sum to the grid
size, produces valid candidates. It found the winner:
    atoms 0001,1000,1010,1011,1110 with counts (98,32,3,32,75)/240.
"""
import sys
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, ".")
from entropy_tools import COEFS, lhs_float

KEYS = [format(i, "04b") for i in range(16)]
PIDX = {p: ["ABCD".index(c) for c in p] for p in COEFS}


def lhs_np(x):
    """x: length-16 prob vector (need not be normalized exactly)."""
    total = 0.0
    for parties, c in COEFS.items():
        idx = PIDX[parties]
        codes = np.zeros(len(x), dtype=np.int64)
        for i in idx:
            codes = codes * 2 + (np.arange(16) >> (3 - i)) % 2
        m = np.bincount(codes, weights=x, minlength=8)
        nz = m[m > 1e-15]
        s = float(-(nz * np.log2(nz)).sum())
        total += c * s
    return total


def neg(x):
    return -lhs_np(x)


def project(x):
    x = np.clip(x, 0, None)
    return x / x.sum()


def random_start(rng, support=None):
    if support is None:
        k = rng.integers(3, 9)
        support = rng.choice(16, size=k, replace=False)
    x = np.zeros(16)
    x[support] = rng.dirichlet(np.ones(len(support)) * rng.uniform(0.3, 3.0))
    return x


def targeted_starts():
    out = []
    cross = {0b0000: .25, 0b0110: .25, 0b1001: .25, 0b1111: .25}
    x = np.zeros(16)
    for i, p in cross.items():
        x[i] = p
    out.append(("cross", x.copy()))
    for _ in range(40):
        y = x + np.random.dirichlet(np.ones(16)) * np.random.uniform(0.02, 0.3)
        out.append(("cross+noise", project(y)))
    alll = np.zeros(16); alll[0] = alll[15] = 0.5
    out.append(("anticorr", alll))
    return out


def hill_climb(x, grid, iters=4000):
    """Grid-restricted hill climbing: move mass 1/grid between atoms."""
    n = grid
    c = np.round(x * n).astype(int)
    c = np.clip(c, 0, None)
    while c.sum() > n:
        c[np.argmax(c)] -= 1
    while c.sum() < n:
        c[np.argmin(c)] += 1
    best = lhs_np(c / n)
    rng = np.random.default_rng(12345)
    for it in range(iters):
        improved = False
        order = rng.permutation(16)
        for i in order:
            if c[i] == 0:
                continue
            for j in range(16):
                if j == i:
                    continue
                c[i] -= 1; c[j] += 1
                v = lhs_np(c / n)
                if v > best + 1e-15:
                    best = v
                    improved = True
                    break
                c[i] += 1; c[j] -= 1
            if improved and best > 0.05:
                break
        if not improved:
            break
    return c, best


def main():
    rng = np.random.default_rng(7)
    results = []
    starts = [("rand%d" % i, random_start(rng)) for i in range(600)]
    starts += [("sparse%d" % i, random_start(rng, support=rng.choice(16, size=rng.integers(3, 7), replace=False))) for i in range(600)]
    starts += targeted_starts()
    for name, x0 in starts:
        x0 = project(x0)
        r = minimize(neg, x0, method="Nelder-Mead",
                     options=dict(maxiter=4000, xatol=1e-10, fatol=1e-12))
        if -r.fun > 1e-9:
            results.append((-r.fun, name, project(r.x)))
    results.sort(reverse=True)
    print("continuous positives (boundary artifacts, see module docstring):", len(results))
    for v, name, x in results[:3]:
        print(f"  {v:.6f} <- {name}")
    best = None
    for v, name, x in results[:30]:
        for grid in (40, 60, 84, 120, 180, 240):
            c, gv = hill_climb(x, grid, iters=3000)
            if gv > 1e-9 and (best is None or gv > best[0]):
                best = (gv, grid, c.copy(), name)
    if best:
        gv, grid, c, name = best
        print(f"BEST grid solution: LHS={gv:.8f} grid=1/{grid} from {name}")
        atoms = {KEYS[i]: c[i] for i in range(16) if c[i]}
        print(atoms)
    else:
        print("grid rationalization failed")


if __name__ == "__main__":
    main()
