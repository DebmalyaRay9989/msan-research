
import numpy as np

RADII = np.array(
    [0.025, 0.05, 0.1, 0.2],
    dtype=np.float64
)


def hybrid_evaluate(
    logits, labels, gradients, offsets, exact_evaluate
):

    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    g = np.asarray(gradients, dtype=np.float64)
    t = np.asarray(offsets, dtype=np.float64)

    if y.ndim != 1 or not len(y):
        raise ValueError("Invalid labels")

    if x.shape != (len(y), 4):
        raise ValueError("Invalid logits shape")

    if g.shape != y.shape:
        raise ValueError("Invalid gradient shape")

    if t.shape != (4,):
        raise ValueError("Invalid offsets shape")

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite logits")

    if not np.all(x[:, :-1] > x[:, 1:]):
        raise ValueError("Expected descending logits")

    if not np.isin(y, [1, 2, 3, 4, 5]).all():
        raise ValueError("Invalid labels")

    if not np.isfinite(g).all() or np.any(g <= 1e-12):
        raise ValueError("Invalid gradients")

    if not np.isfinite(t).all():
        raise ValueError("Nonfinite offsets")

    with np.errstate(all="ignore"):

        z = x + t

        if not np.isfinite(z).all():
            raise ValueError("Adjusted-logit overflow")

        # Outward bounds for rounded binary64 sums.
        lower = np.nextafter(z, -np.inf)
        upper = np.nextafter(z, np.inf)

        # Establish strict adjusted-logit ordering.
        order_known = np.all(
            lower[:, :-1] > upper[:, 1:],
            axis=1
        )

        # Establish each adjusted logit's sign.
        positive_known = lower > 0
        nonpositive_known = upper <= 0

        sign_known = np.all(
            positive_known | nonpositive_known,
            axis=1
        )

        prediction = 1 + positive_known.sum(axis=1)

        correctness = prediction == y

        # Bounds on the absolute adjusted logits.
        crosses_zero = (
            (lower <= 0) & (upper >= 0)
        )

        abs_lower = np.where(
            crosses_zero,
            0.0,
            np.minimum(
                np.abs(lower),
                np.abs(upper)
            )
        )

        abs_upper = np.maximum(
            np.abs(lower),
            np.abs(upper)
        )

        margin_lower = abs_lower.min(axis=1)
        margin_upper = abs_upper.min(axis=1)

        # Outward bounds on radius * gradient.
        products = g[:, None] * RADII[None, :]

        threshold_lower = np.nextafter(
            products, -np.inf
        )

        threshold_upper = np.nextafter(
            products, np.inf
        )

        definitely_true = (
            margin_lower[:, None] > threshold_upper
        )

        definitely_false = (
            margin_upper[:, None] <= threshold_lower
        )

        margins_known = np.all(
            definitely_true | definitely_false,
            axis=1
        )

        needs_exact = (
            ~order_known
            | ~sign_known
            | (correctness & ~margins_known)
        )

        flags = (
            definitely_true
            & correctness[:, None]
        )

        flags[~correctness] = False

    # Ambiguous rows use the authenticated exact prototype.
    if np.any(needs_exact):

        exact_ok, exact_flags = exact_evaluate(
            x[needs_exact],
            y[needs_exact],
            g[needs_exact],
            t
        )

        correctness[needs_exact] = exact_ok
        flags[needs_exact] = exact_flags

    telemetry = {
        "rows": int(len(y)),
        "fast_rows": int((~needs_exact).sum()),
        "fallback_rows": int(needs_exact.sum())
    }

    return correctness, flags, telemetry
