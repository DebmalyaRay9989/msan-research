"""Deterministic scalar cross-check on binary fractions with exact divisions."""
import json
from fractions import Fraction
import numpy as np
from msan_research import evaluate


def verify(n=100000):
    rng = np.random.default_rng(7001)
    x = rng.integers(-64, 65, size=(n, 1)) / 32 - np.arange(4) / 2
    g = 2.0 ** rng.integers(-1, 5, size=n)
    y = rng.integers(1, 6, size=n)
    for offsets in ([0]*4, [.125, 0, -.125, -.25]):
        ok, flags = evaluate(x, y, g, offsets)
        for i, row in enumerate(x):
            v = [Fraction(float(a))+Fraction(b) for a,b in zip(row,offsets)]
            correct = 1+sum(a>0 for a in v)==int(y[i])
            margin = min(map(abs,v))/Fraction(float(g[i]))
            ref = [correct and margin>Fraction(r) for r in (.025,.05,.1,.2)]
            if bool(ok[i])!=correct or flags[i].tolist()!=ref:
                raise AssertionError((i, offsets))
    return dict(seed=7001, rows=n, policies=2, boolean_checks=n*2*5, mismatches=0)


if __name__ == "__main__":
    print(json.dumps(verify()))
