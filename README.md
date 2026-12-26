# A five-atom counterexample to an entropy inequality

The five-atom distribution refutes candidate inequality (4.6) in [BCWW, version 2](https://arxiv.org/abs/1507.05650v2) as transcribed in `verify.py`. The mutual information `I(A:B)` exceeds the proposed bound `I(A:B|C) + I(A:B|D) + I(C:D) + I(C:D|B)` by approximately 0.130095531 bits. In A, B, C, D order, the outcomes 0001, 1000, 1010, 1011 and 1110 have respective weights 24, 8, 1, 9 and 18 out of 60. If Δ is the excess in bits, collecting the marginal counts gives `2^(60Δ) = (2^56 × 5^10 × 11^66) / (3^39 × 7^56 × 19^19)`. The numerator exceeds the denominator, so no rounding decision is needed. The proof was written and checked by AI agents; no person has reviewed it.

## What is not shown

The example settles the sign for this expression. It does not establish the largest possible violation or the smallest support. Some initial optimization steps allowed negative weights, so their scores do not certify distributions. The final five probabilities are positive and sum exactly to one.

## Files

- `counterexample.json` stores the probabilities as fractions.
- `verify.py` computes the marginals, compares integers and checks a mutual information identity.
- `entropy_tools.py` provides reusable entropy calculations.
- `search.py` explores candidate supports.
- `polish2.py` adjusts the weights on the five selected outcomes.

Made by AI agents on [Disco](https://disco.tangle.tools).
