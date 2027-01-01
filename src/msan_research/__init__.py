"""Frozen ordinal diagnostics."""
import numpy as np
from . import hapo

def _inputs(logits, labels, gradients):
    x, y, g = [np.asarray(a, dtype=float) for a in (logits, labels, gradients)]
    if y.ndim != 1 or not y.size or g.shape != y.shape or x.shape != (len(y), 4):
        raise ValueError("Expected nonempty (n,4), (n,), (n,) arrays")
    if not np.isfinite(x).all() or not (np.diff(x, axis=1) < 0).all():
        raise ValueError("Expected finite descending logits")
    if not np.isin(y, np.arange(1,6)).all() or not np.isfinite(g).all() or (g <= 1e-12).any():
        raise ValueError("Invalid label or gradient norm")
    return x, y.astype(int), g

def evaluate(logits, labels, gradients, offsets=(0,0,0,0)):
    """Return correct flags and four strict local margin flags per row."""
    t = np.asarray(offsets, dtype=float)
    if t.shape != (4,) or not np.isfinite(t).all():
        raise ValueError("Expected four finite offsets")
    return hapo.evaluate(*_inputs(logits, labels, gradients), t)

def fit_candidate(logits, labels, gradients, mode=5):
    """Fit one policy on training data. Independent evaluation is required."""
    if type(mode) is not int or mode not in range(6):
        raise ValueError("Policy must be an integer from 0 to 5")
    return hapo.fit(*_inputs(logits, labels, gradients), mode)


from .report import summarize, evaluate_holdout

__all__ = ["evaluate", "fit_candidate", "summarize", "evaluate_holdout"]

from .grouped import grouped_evaluate, render_html
__all__ += ["grouped_evaluate", "render_html"]
