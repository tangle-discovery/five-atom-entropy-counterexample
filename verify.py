#!/usr/bin/env python3
"""Exact verification that the distribution in counterexample.json violates
BCWW candidate inequality (4.6) (arXiv:1507.05650v2, eq. (4.6)/(27)):

    S(ABD)+S(ABC)+S(BCD)-2S(BD)-2S(BC)+S(CD)-S(AD)-S(AC)-S(AB)+2S(B)+S(A) <= 0

Everything is computed in exact rational arithmetic (fractions.Fraction).
The sign of the violation is decided by an exact INTEGER comparison, so the
result "LHS > 0" is a proof, not a floating-point estimate:

    LHS = sum_over_marginal_values (-c * p) * log2(p)
        = (1/K) * log2( N / D )        with N, D exact integers,
    hence LHS > 0  <=>  N > D.

Exit code 0 iff the exact violation holds (and the float LHS agrees).
"""
import json
import sys
from fractions import Fraction
from math import log2

COEFS = {"ABD": 1, "ABC": 1, "BCD": 1, "BD": -2, "BC": -2, "CD": 1,
         "AD": -1, "AC": -1, "AB": -1, "B": 2, "A": 1}


def marginal(atoms, parties):
    idx = ["ABCD".index(c) for c in parties]
    m = {}
    for k, p in atoms.items():
        key = "".join(k[i] for i in idx)
        m[key] = m.get(key, Fraction(0)) + p
    return m


def main():
    atoms = {k: Fraction(v) for k, v in json.load(open("counterexample.json"))["atoms"].items()}
    assert all(len(k) == 4 and set(k) <= {"0", "1"} for k in atoms), "atoms must be 4-bit strings"
    assert all(p >= 0 for p in atoms.values()) and sum(atoms.values()) == 1, \
        "probabilities must be non-negative and sum to 1"

    def Sf(parties):
        m = marginal(atoms, parties)
        return -sum(float(p) * log2(float(p)) for p in m.values() if p > 0)

    print("Distribution (bit order A,B,C,D):")
    for k in sorted(atoms):
        print(f"  {k} -> {atoms[k]}")

    print("\nMarginal entropies (bits):")
    for parties in ["A", "B", "AB", "AC", "AD", "BC", "BD", "CD", "ABC", "ABD", "BCD"]:
        print(f"  S({parties:<3}) = {Sf(parties)!r:<22}  {marginal(atoms, parties)}")

    lhs_float = Sf("ABD") + Sf("ABC") + Sf("BCD") - 2 * Sf("BD") - 2 * Sf("BC") + Sf("CD") \
        - Sf("AD") - Sf("AC") - Sf("AB") + 2 * Sf("B") + Sf("A")
    print(f"\nLHS (float, as in the success check) = {lhs_float!r}")

    # ---- exact certificate ----
    # coefficient of log2(p):  sum over marginals M, values v with P_M(v)=p,
    # of c_M * (-p).
    coef = {}
    for parties, c in COEFS.items():
        for p in marginal(atoms, parties).values():
            if p > 0:
                coef[p] = coef.get(p, Fraction(0)) + Fraction(c) * p
    K = 1
    from math import lcm
    for v in coef.values():
        K = lcm(K, v.denominator)
    N = 1  # N/D = product of p^k  (k>0 -> numerator, k<0 -> denominator)
    D = 1
    for p, v in coef.items():
        k = int(-v * K)
        if k == 0:
            continue
        val = Fraction(p.numerator ** abs(k), p.denominator ** abs(k))
        if k > 0:
            N *= val.numerator
            D *= val.denominator
        else:
            D *= val.numerator
            N *= val.denominator
    base = Fraction(N, D)  # reduce
    print(f"\nExact certificate: LHS = log2(N/D)/{K}, with")
    print(f"  N = {base.numerator}")
    print(f"  D = {base.denominator}")
    print(f"  N > D : {base.numerator > base.denominator}   (exact integer comparison)")
    if base.numerator > base.denominator:
        print(f"  => LHS = {log2(float(base)) / K!r} > 0 : the inequality is VIOLATED.")
    try:
        import mpmath as mp
        mp.mp.dps = 50
        val = mp.log(mp.mpf(base.numerator) / mp.mpf(base.denominator)) / mp.log(2) / K
        print(f"  LHS (mpmath, 50 digits) = {val}")
    except ImportError:
        pass

    # exact conditional independence proofs (rational arithmetic, no floats)
    def cond_indep(x, y, z):
        mz = marginal(atoms, z)
        ix, iy, iz = (["ABCD".index(c) for c in s] for s in (x, y, z))
        for vz in mz:
            px, py, pxy = {}, {}, {}
            for k, p in atoms.items():
                if "".join(k[i] for i in iz) != vz:
                    continue
                kx, ky = "".join(k[i] for i in ix), "".join(k[i] for i in iy)
                px[kx] = px.get(kx, Fraction(0)) + p
                py[ky] = py.get(ky, Fraction(0)) + p
                pxy[kx + ky] = pxy.get(kx + ky, Fraction(0)) + p
            for kxy, p in pxy.items():
                # P(XY|Z=vz) = P(X|Z=vz) P(Y|Z=vz)  <=>  P(XY,vz) P(vz) = P(X,vz) P(Y,vz)
                if p * mz[vz] != px[kxy[:len(x)]] * py[kxy[len(x):]]:
                    return False
        return True

    print(f"\nExact conditional independences (rational arithmetic):")
    print(f"  A _|_ B given C : {cond_indep('A', 'B', 'C')}")
    print(f"  A _|_ B given D : {cond_indep('A', 'B', 'D')}")

    # ---- independent cross-check via the identity ----
    # LHS = I(A:B) - I(A:B|C) - I(A:B|D) - I(C:D) - I(C:D|B)
    def I(x, y, z=None):
        if z is None:
            return Sf(x) + Sf(y) - Sf(x + y)
        return Sf(x + z) + Sf(y + z) - Sf(x + y + z) - Sf(z)

    lhs_id = I("A", "B") - I("A", "B", "C") - I("A", "B", "D") - I("C", "D") - I("C", "D", "B")
    print(f"\nIdentity cross-check LHS = I(A:B) - I(A:B|C) - I(A:B|D) - I(C:D) - I(C:D|B)")
    print(f"  I(A:B)    = {I('A', 'B')!r}")
    print(f"  I(A:B|C)  = {I('A', 'B', 'C')!r}   (0 up to float rounding)")
    print(f"  I(A:B|D)  = {I('A', 'B', 'D')!r}   (0 up to float rounding)")
    print(f"  I(C:D)    = {I('C', 'D')!r}")
    print(f"  I(C:D|B)  = {I('C', 'D', 'B')!r}")
    print(f"  LHS(identity) = {lhs_id!r}   |difference| = {abs(lhs_id - lhs_float):.2e}")

    ok_exact = base.numerator > base.denominator
    ok_float = lhs_float > 1e-6
    print("\nRESULT:", "VIOLATED (exact proof)" if ok_exact and ok_float else "not violated")
    return 0 if ok_exact and ok_float else 1


if __name__ == "__main__":
    sys.exit(main())
