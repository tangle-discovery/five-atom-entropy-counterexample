"""Correct polish: bounded SLSQP on the 5-atom support + exact-sum grid walk.

Estimates a local optimum on the selected support
{0001, 1000, 1010, 1011, 1110} is LHS = 0.1306834495, and produces clean
near-optimal grid points:
    1/40:  (15,6,1,6,12)/40  -> 0.12811949
    1/60:  (24,8,1,9,18)/60  -> 0.13009553   <- shipped in counterexample.json
    1/240: (98,32,3,32,75)/240 -> 0.13065990
"""
import sys
sys.path.insert(0, ".")
import numpy as np
from scipy.optimize import minimize
from entropy_tools import lhs_float

support = ["0001", "1000", "1010", "1011", "1110"]


def neg(w):
    w = np.asarray(w, float)
    if np.any(w < -1e-12) or abs(w.sum() - 1) > 1e-6:
        return 1e6 + abs(w.sum() - 1) * 1e3
    atoms = {k: wi for k, wi in zip(support, w) if wi > 0}
    return -lhs_float(atoms)


con = dict(type="eq", fun=lambda w: w.sum() - 1)
best = None
rng = np.random.default_rng(0)
starts = [np.array([98, 32, 3, 32, 75]) / 240] + [rng.dirichlet(np.ones(5) * rng.uniform(0.2, 5)) for _ in range(200)]
for w0 in starts:
    r = minimize(neg, w0, method="SLSQP", bounds=[(0, 1)] * 5,
                 constraints=[con], options=dict(maxiter=500, ftol=1e-14))
    if r.success and -r.fun > (best[0] if best else -1):
        best = (-r.fun, np.clip(r.x, 0, 1) / np.clip(r.x, 0, 1).sum())
print(f"best continuous on support: LHS = {best[0]:.10f}")
print({k: round(v, 8) for k, v in zip(support, best[1])})


def grid_hill(grid, w0, iters=200000, seed=1):
    c = np.round(np.asarray(w0) * grid).astype(int)
    c = np.clip(c, 0, None)
    while c.sum() > grid:
        c[np.argmax(c)] -= 1
    while c.sum() < grid:
        c[np.argmax(c == 0)] += 1

    def val(c):
        return lhs_float({k: v / grid for k, v in zip(support, c) if v > 0})
    curv = val(c)
    rng = np.random.default_rng(seed)
    for _ in range(iters):
        i, j = rng.integers(0, 5, 2)
        if i == j or c[i] == 0:
            continue
        c[i] -= 1
        c[j] += 1
        v = val(c)
        if v > curv:
            curv = v
        else:
            c[i] += 1
            c[j] -= 1
    return curv, c


overall = None
for grid in (40, 48, 60, 80, 96, 120, 160, 240):
    v, c = grid_hill(grid, best[1], iters=300000)
    print(f"grid 1/{grid}: LHS = {v:.8f}, counts = {list(c)}")
    if v > 0 and (overall is None or v > overall[0]):
        overall = (v, grid, c.copy())
print("OVERALL:", overall[0], f"grid=1/{overall[1]}", {support[i]: overall[2][i] for i in range(5) if overall[2][i]})
