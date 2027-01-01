"""Aggregate ordinal evaluation. No sample identifiers are returned."""
import numpy as np
from . import _inputs, evaluate, fit_candidate, hapo


def summarize(logits, labels, gradients, offsets=(0, 0, 0, 0)) -> dict:
    """Return a JSON-ready report. Confusion rows are true levels 1 through 5."""
    x, y, g = _inputs(logits, labels, gradients)
    t = np.asarray(offsets, dtype=float)
    with np.errstate(over="raise", invalid="raise"):
        try:
            correct, above = evaluate(x, y, g, t)
            pred = 1 + ((x + t) > 0).sum(axis=1)
        except FloatingPointError as exc:
            raise ValueError("Nonfinite intermediate during evaluation") from exc
    matrix = np.zeros((5, 5), dtype=np.int64)
    np.add.at(matrix, (y - 1, pred - 1), 1)
    return dict(rows=len(y), offsets=t.tolist(), accuracy=float(correct.mean()),
                mae=float(np.abs(y - pred).mean()), confusion=matrix.tolist(),
                support=matrix.sum(axis=1).tolist(), radii=hapo.RADII.tolist(),
                correct_above_count=above.sum(axis=0).tolist(),
                correct_above_rate=above.mean(axis=0).tolist())


def _groups(values, size):
    if isinstance(values, (str, bytes)):
        raise ValueError("Supply a sequence of group IDs")
    items = list(values)
    if len(items) != size or any(isinstance(v, bool) or
            not isinstance(v, (str, int, np.integer)) or not str(v).strip()
            for v in items):
        raise ValueError("Expected one nonempty string or integer group ID per row")
    return {str(v).strip().casefold() for v in items}


def evaluate_holdout(calibration, held_out, calibration_groups, held_out_groups, mode=5) -> dict:
    """Fit one fixed mode on calibration and evaluate once on disjoint groups."""
    train = _inputs(*calibration)
    test = _inputs(*held_out)
    a = _groups(calibration_groups, len(train[1]))
    b = _groups(held_out_groups, len(test[1]))
    if a & b:
        raise ValueError("Overlapping group IDs between calibration and evaluation")
    offsets = fit_candidate(*train, mode=mode)
    return dict(mode=mode, calibration_groups=len(a), held_out_groups=len(b),
                baseline=summarize(*test), adjusted=summarize(*test, offsets=offsets))
