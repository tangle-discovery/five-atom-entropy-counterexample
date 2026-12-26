"""Exact and floating evaluators of the BCWW candidate inequality (4.6).

LHS = S(ABD)+S(ABC)+S(BCD)-2S(BD)-2S(BC)+S(CD)-S(AD)-S(AC)-S(AB)+2S(B)+S(A)
Atoms are 4-bit strings, bit order A,B,C,D (positions 1..4).
"""
from fractions import Fraction

COEFS = {
    "ABD": 1, "ABC": 1, "BCD": 1,
    "BD": -2, "BC": -2,
    "CD": 1,
    "AD": -1, "AC": -1, "AB": -1,
    "B": 2, "A": 1,
}


def marginal(atoms, parties):
    idx = ["ABCD".index(c) for c in parties]
    m = {}
    for k, p in atoms.items():
        key = "".join(k[i] for i in idx)
        m[key] = m.get(key, 0) + p
    return m


def lhs_float(atoms):
    """atoms: dict bitstring -> float probability. Returns LHS (float, bits)."""
    total = 0.0
    for parties, c in COEFS.items():
        m = marginal(atoms, parties)
        s = -sum(p * __import__("math").log2(p) for p in m.values() if p > 0)
        total += c * s
    return total


def lhs_exact_terms(atoms):
    """atoms: dict bitstring -> Fraction. Returns (terms, K) where
    LHS = (1/K) * sum(k_r * log2(r) for r, k_r in terms.items()),
    terms: dict Fraction -> int, K > 0 int. Exact certificate basis."""
    from math import lcm
    coef = {}  # Fraction prob of a marginal value -> rational coefficient
    for parties, c in COEFS.items():
        m = marginal(atoms, parties)
        for p in m.values():
            if p > 0:
                # c*S(M) contributes c * (-p*log2 p) for each marginal value p
                coef[p] = coef.get(p, Fraction(0)) + Fraction(c) * p
    # each term contributes coef[p] * (-log2 p)
    K = 1
    for v in coef.values():
        K = lcm(K, v.denominator)
    terms = {}
    for p, v in coef.items():
        k = int(-v * K)  # integer coefficient of log2(p)
        if k != 0:
            terms[p] = terms.get(p, 0) + k
    return terms, K


def lhs_certificate(atoms):
    """Exact sign certificate: LHS > 0 iff prod(p^k_p) > 1 (as exact Fraction).
    Returns (terms, K, base) with LHS = log2(base)/K."""
    terms, K = lhs_exact_terms(atoms)
    num = 1
    den = 1
    for p, k in terms.items():
        assert isinstance(p, Fraction) and p > 0
        e = abs(k)
        val = Fraction(p.numerator ** e, p.denominator ** e)
        if k > 0:
            num *= val
        else:
            den *= val
    base = Fraction(num, den)
    return terms, K, base


def lhs_mpmath(atoms, dps=60):
    import mpmath as mp
    mp.mp.dps = dps
    terms, K = lhs_exact_terms(atoms)
    total = mp.mpf(0)
    for p, k in terms.items():
        pf = mp.mpf(p.numerator) / mp.mpf(p.denominator)
        total += k * mp.log(pf) / mp.log(2)
    return total / K
