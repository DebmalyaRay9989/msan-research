"""Five-component research kernels. Public input checks live in monitoring."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def check(ok, message):
    if not ok:
        raise ValueError(message)


class APSDPriorEstimator:
    def __init__(self, variance_floor=1e-06, max_iter=2000, tolerance=1e-09):
        self.variance_floor = float(variance_floor)
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y)
        check(x.ndim == 1, "Expected scalar features")
        check(len(x) == len(y), "Reference size mismatch")
        check(np.isfinite(x).all(), "Non-finite reference")
        self.classes_ = np.unique(y)
        check(len(self.classes_) >= 2, "At least two classes required")
        means = []
        variances = []
        counts = []
        for label in self.classes_:
            group = x[y == label]
            check(len(group) >= 2, "Insufficient reference class observations")
            means.append(float(group.mean()))
            variances.append(max(float(group.var(ddof=1)), self.variance_floor))
            counts.append(len(group))
        self.means_ = np.asarray(means)
        self.variances_ = np.asarray(variances)
        self.source_prior_ = np.asarray(counts, dtype=float) / len(x)
        return self

    def log_density(self, x):
        x = np.asarray(x, dtype=float)
        check(x.ndim == 1, "Expected scalar features")
        check(len(x) > 0, "Empty monitoring batch")
        check(np.isfinite(x).all(), "Non-finite observations")
        residual = x[:, None] - self.means_[None, :]
        return -0.5 * (
            np.log(2 * np.pi * self.variances_) + residual**2 / self.variances_
        )

    def estimate(self, x):
        log_f = self.log_density(x)
        n, k = log_f.shape
        pi = self.source_prior_.copy()
        history = []
        converged = False
        for iteration in range(self.max_iter):
            joint = log_f + np.log(np.maximum(pi, 1e-300))[None, :]
            normalizer = logsumexp(joint, axis=1)
            likelihood = float(normalizer.mean())
            history.append(likelihood)
            if len(history) > 1:
                check(history[-1] >= history[-2] - 1e-10, "EM likelihood decreased")
            responsibilities = np.exp(joint - normalizer[:, None])
            updated = responsibilities.mean(axis=0)
            updated = np.maximum(updated, 1e-300)
            updated /= updated.sum()
            change = np.max(np.abs(updated - pi))
            pi = updated
            if change <= self.tolerance:
                converged = True
                break
        check(np.isfinite(pi).all(), "Non-finite prior estimate")
        check(np.all(pi >= 0), "Negative mixture weight")
        check(abs(pi.sum() - 1) <= 1e-12, "Simplex constraint violation")
        final_ll = float(logsumexp(log_f + np.log(pi)[None, :], axis=1).mean())
        check(final_ll >= history[-1] - 1e-10, "Final likelihood decreased")
        source_ll = float(
            logsumexp(log_f + np.log(self.source_prior_)[None, :], axis=1).mean()
        )
        log_mix = logsumexp(log_f + np.log(pi)[None, :], axis=1)
        density_ratio = np.exp(log_f - log_mix[:, None])
        tangent = np.vstack([np.eye(k - 1), -np.ones((1, k - 1))])
        tangent, _ = np.linalg.qr(tangent)
        design = density_ratio @ tangent
        singular = np.linalg.svd(design / np.sqrt(n), compute_uv=False)
        smallest = float(singular[-1])
        condition = float(singular[0] / smallest) if smallest > 1e-12 else None
        return {
            "prior": pi,
            "iterations": iteration + 1,
            "converged": converged,
            "log_likelihood": final_ll,
            "likelihood_gain": final_ll - source_ll,
            "smallest_singular_value": smallest,
            "condition_number": condition,
            "monotonic": True,
        }

    def overlap(self):
        overlaps = []
        for i in range(len(self.classes_)):
            for j in range(i + 1, len(self.classes_)):
                vi = self.variances_[i]
                vj = self.variances_[j]
                distance = self.means_[i] - self.means_[j]
                coefficient = np.sqrt(2 * np.sqrt(vi * vj) / (vi + vj)) * np.exp(
                    -(distance**2) / (4 * (vi + vj))
                )
                overlaps.append(float(coefficient))
        return max(overlaps)


def linear(x, m, w):
    v = m.variances_
    r = x[:, None] - m.means_
    a = np.exp(-0.5 * r * r / v) / np.sqrt(v)
    ratio = a / np.maximum(a @ w, 1e-250)[:, None]
    u = ratio * r / v @ w
    h = ratio[:, :-1] - ratio[:, [-1]]
    z = u - h @ np.linalg.solve(h.T @ h + 1e-06 * len(x) * np.eye(4), h.T @ u)
    info = z @ z
    return (
        abs(z.sum()) / np.sqrt(info + 1),
        np.clip(z.sum() / (info + 1), -1, 1),
        info / len(x),
    )


def joint(x, m, w):
    var = m.variances_
    res = x[:, None] - m.means_

    def fun(z):
        y = res - z[5]
        a = np.exp(-0.5 * y * y / var) / np.sqrt(2 * np.pi * var)
        den = np.maximum(a @ z[:5], 1e-200)
        rat = a / den[:, None]
        return (
            -np.log(den).mean(),
            -np.r_[rat.mean(0), np.mean(rat * y / var @ z[:5])],
        )

    base = fun(np.r_[w, 0])[0]
    best = base
    sol = np.r_[w, 0]
    successes = 0
    for d in [-0.7, 0.0, 0.7]:
        z0 = np.r_[w if d == 0 else np.ones(5) / 5, d]
        ans = minimize(
            fun,
            z0,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 5 + [(-1.0, 1.0)],
            constraints={
                "type": "eq",
                "fun": lambda z: z[:5].sum() - 1,
                "jac": lambda z: np.r_[np.ones(5), 0.0],
            },
            options={"ftol": 1e-09, "maxiter": 120},
        )
        if ans.success and abs(ans.x[:5].sum() - 1) < 1e-07:
            successes += 1
            if ans.fun < best:
                best = ans.fun
                sol = ans.x
    return (sol, 2 * len(x) * (base - best), successes)


class Packed:
    """Finite, one-row inference only. Traverse one node per tree at each depth."""

    def __init__(self, model, np):
        self.np = np
        self.cols = list(model.feature_names_in_)
        trees = [m.tree_ for m in model.estimators_]
        check(
            list(model.classes_) == [0, 1] and model.n_jobs == 1,
            "Expected serial binary forest",
        )
        self.depth = max((t.max_depth for t in trees))
        self.starts = np.cumsum([0] + [t.node_count for t in trees[:-1]], dtype=np.intp)

        def cat(key):
            return np.concatenate([getattr(t, key) for t in trees])

        left = cat("children_left")
        leaf = left < 0
        ids = np.arange(len(left))
        offsets = np.repeat(self.starts, [t.node_count for t in trees])
        self.left = np.where(leaf, ids, left + offsets)
        self.right = np.where(leaf, ids, cat("children_right") + offsets)
        self.feat = np.where(leaf, 0, cat("feature"))
        self.threshold = cat("threshold")
        self.val = cat("value")[:, 0, :].copy()
        check(
            self.val.shape[1] == 2 and np.allclose(self.val[leaf].sum(1), 1),
            "Leaf probabilities",
        )

    def leaves(self, frame):
        np = self.np
        check(
            frame.shape == (1, len(self.cols)) and list(frame.columns) == self.cols,
            "Feature schema",
        )
        x = frame.to_numpy(dtype=np.float32)[0]
        return self.walk(x)

    def walk(self, x):
        np = self.np
        check(np.isfinite(x).all(), "Nonfinite feature")
        nodes = self.starts
        for _ in range(self.depth):
            nodes = np.where(
                x[self.feat[nodes]] <= self.threshold[nodes],
                self.left[nodes],
                self.right[nodes],
            )
        return nodes

    def predict_proba(self, frame):
        return self.np.add.accumulate(self.val[self.leaves(frame)], axis=0)[-1:] / len(
            self.starts
        )


def fast_once(x, m, w, linear, np):
    var = m.variances_
    means = m.means_
    y = x[:, None] - means
    norm = 1 / np.sqrt(var)

    def dens(d):
        return np.exp(-0.5 * (y - d) ** 2 / var) * norm

    base = np.log(dens(0) @ w).sum()
    best = 0.0
    delta = 0.0
    values = linear(x, m, w)
    u = values[1]
    for initial in (u, np.clip(x.mean() - means.mean(), -1, 1)):
        loc = means - initial
        idx = np.clip(np.searchsorted(means, loc), 1, 4)
        t = np.clip((loc - means[idx - 1]) / (means[idx] - means[idx - 1]), 0, 1)
        p = np.bincount(idx, weights=w * t, minlength=5) + np.bincount(
            idx - 1, weights=w * (1 - t), minlength=5
        )
        p = 0.99 * p + 0.002
        d = initial
        for j in range(8):
            a = dens(d) * p
            den = a.sum(1)
            resp = a / den[:, None]
            p = resp.mean(0)
            r = resp / var
            d = np.clip((r * y).sum() / (r.sum() + 1), -1, 1)
        ll = 2 * (np.log(dens(d) @ p).sum() - base) - d * d
        if ll > best:
            best = ll
            delta = d
    return (best, delta, values)
