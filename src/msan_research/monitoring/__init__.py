"""Explicit, opt-in five-component monitoring with a caller-supplied forest."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.utils.validation import check_is_fitted
from ._kernels import APSDPriorEstimator, Packed, fast_once, joint, linear

FEATURES = tuple(
    "monitor_size EM Score_ratio Fast_ratio information abs_step "
    "abs_fast_delta estimate_gap sign_disagreement converged".split()
)
__all__ = ["FEATURES", "Policy", "Monitor", "Result", "route"]


def _number(v):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) or not isfinite(v):
        raise ValueError("Expected a finite real scalar")
    return float(v)


@dataclass(frozen=True)
class Policy:
    """One calibrated set of cutoffs for one monitor size."""

    size: int
    gate_cut: float
    fast_cut: float
    score_cut: float
    joint_cut: float
    threshold: float

    def __post_init__(self):
        if type(self.size) is not int or self.size not in (100, 500):
            raise ValueError("Monitor size must be 100 or 500")
        if not 0 <= _number(self.gate_cut) <= 1:
            raise ValueError("Gate cutoff must lie in [0,1]")
        for name in ("fast_cut", "score_cut", "joint_cut", "threshold"):
            if _number(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")

    @classmethod
    def from_records(cls, size, policy, baseline):
        """Read already parsed policy and robust threshold dictionaries."""
        if tuple(policy["features"]) != FEATURES:
            raise ValueError("Incorrect feature order")
        cuts = baseline[str(size)]
        return cls(
            size,
            policy["gate_cut"],
            cuts["Fast"],
            cuts["Score"],
            cuts["Joint"],
            policy["thresholds"][str(size)],
        )


def _escalate(p, f, policy):
    if not 0 <= _number(p) <= 1 or _number(f) < 0:
        raise ValueError("Invalid probability or normalized Fast score")
    return bool(p > policy.gate_cut and f <= 1)


def route(probability, fast_ratio, policy, joint_ratio=None):
    """Return (escalated, adaptive_score, detected) for normalized scores."""
    escalate = _escalate(probability, fast_ratio, policy)
    score = float(fast_ratio)
    if escalate:
        if joint_ratio is None or _number(joint_ratio) < 0:
            raise ValueError("Escalated cases require a nonnegative Joint ratio")
        score = max(score, float(joint_ratio))
    return escalate, score, bool(score > policy.threshold)


@dataclass(frozen=True)
class Result:
    probability: float
    fast_ratio: float
    joint_ratio: float | None
    escalated: bool
    adaptive_score: float
    detected: bool
    converged: bool
    iterations: int


class Monitor:
    """Snapshot a fitted binary forest and reference population. No disk I/O."""

    def __init__(self, reference, labels, forest, policy):
        if not isinstance(policy, Policy):
            raise TypeError("Expected Policy")
        x = np.asarray(reference, dtype=float)
        labels = np.asarray(labels)
        if (
            x.ndim != 1
            or x.shape != labels.shape
            or labels.dtype.kind not in "iuf"
            or not np.isfinite(labels).all()
            or np.unique(labels).size != 5
        ):
            raise ValueError(
                "Expected five ordered numeric labels and scalar references"
            )
        prior = APSDPriorEstimator().fit(x, labels)
        if not (np.diff(prior.means_) > 0).all():
            raise ValueError("Class means must increase with label order")
        if not isinstance(forest, ExtraTreesClassifier):
            raise TypeError("Expected fitted ExtraTreesClassifier")
        check_is_fitted(forest)
        if (
            forest.n_outputs_ != 1
            or tuple(getattr(forest, "feature_names_in_", ())) != FEATURES
            or forest.n_jobs != 1
            or not np.array_equal(forest.classes_, [0, 1])
        ):
            raise ValueError(
                "Expected serial binary forest with ordered monitoring features"
            )
        self._packed = Packed(forest, np)
        self._prior = prior
        self._policy = policy

    def evaluate(self, observations):
        """Evaluate one monitor. Inspect converged before using the result."""
        y = np.asarray(observations, dtype=float)
        pol, m, forest = self._policy, self._prior, self._packed
        if y.shape != (pol.size,) or not np.isfinite(y).all():
            raise ValueError("Expected a finite 1-D monitor matching policy.size")
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            fit = m.estimate(y)
            w = fit["prior"]
            fast, d, (s, step, info) = fast_once(y, m, w, linear, np)
            f = fast / pol.fast_cut
            features = np.asarray(
                [
                    len(y),
                    abs(y.mean() - w @ m.means_),
                    s / pol.score_cut,
                    f,
                    info,
                    abs(step),
                    abs(d),
                    abs(step - d),
                    float(np.sign(step) != np.sign(d)),
                    int(fit["converged"]),
                ],
                dtype=np.float32,
            )
            nodes = forest.walk(features)
            p = np.add.accumulate(forest.val[nodes, 1])[-1] / len(forest.starts)
            j = None
            if _escalate(p, f, pol):
                _, value, ok = joint(y, m, w)
                if not ok:
                    raise RuntimeError("No Joint optimization start succeeded")
                j = float(value / pol.joint_cut)
            gate, score, flag = route(p, f, pol, j)
            return Result(
                float(p),
                float(f),
                j,
                gate,
                score,
                flag,
                bool(fit["converged"]),
                int(fit["iterations"]),
            )
