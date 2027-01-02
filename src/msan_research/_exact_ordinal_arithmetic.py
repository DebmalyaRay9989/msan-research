"""Private research prototype.

Exact integer comparisons on stored binary64 inputs.
Not a replacement for the published M-SAN package.
"""

import numpy as np

RADII = (0.025, 0.05, 0.1, 0.2)


def binary_ratio(value):
    return float(value).as_integer_ratio()


def add_ratio(a, b):
    an, ad = a
    bn, bd = b

    return (
        an * bd + bn * ad,
        ad * bd
    )


def multiply_ratio(a, b):
    return a[0] * b[0], a[1] * b[1]


def greater(a, b):
    return a[0] * b[1] > b[0] * a[1]


def absolute_ratio(a):
    return abs(a[0]), a[1]


def minimum_ratio(values):
    smallest = values[0]

    for candidate in values[1:]:
        if greater(smallest, candidate):
            smallest = candidate

    return smallest


def evaluate(logits, labels, gradients,
             offsets=(0, 0, 0, 0)):

    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    g = np.asarray(gradients, dtype=np.float64)
    t = np.asarray(offsets, dtype=np.float64)

    if y.ndim != 1 or not len(y):
        raise ValueError("Expected nonempty labels")

    if x.shape != (len(y), 4):
        raise ValueError("Expected four logits per row")

    if g.shape != y.shape:
        raise ValueError("Gradient shape mismatch")

    if t.shape != (4,):
        raise ValueError("Expected four offsets")

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input logits")

    if not np.all(x[:, :-1] > x[:, 1:]):
        raise ValueError("Expected descending logits")

    if not np.isin(y, [1, 2, 3, 4, 5]).all():
        raise ValueError("Invalid ordinal labels")

    if not np.isfinite(g).all() or np.any(g <= 1e-12):
        raise ValueError("Invalid gradient norm")

    if not np.isfinite(t).all():
        raise ValueError("Nonfinite offsets")

    # Explicitly reject binary64 adjusted-logit overflow.
    with np.errstate(over="ignore", invalid="ignore"):
        adjusted = x + t

    if not np.isfinite(adjusted).all():
        raise ValueError("Adjusted-logit overflow")

    offset_ratios = [binary_ratio(v) for v in t]
    radius_ratios = [binary_ratio(r) for r in RADII]

    correctness = np.zeros(len(y), dtype=bool)
    flags = np.zeros((len(y), 4), dtype=bool)

    for i, row in enumerate(x):

        values = [
            add_ratio(
                binary_ratio(v),
                offset_ratios[j]
            )
            for j, v in enumerate(row)
        ]

        for j in range(3):
            if not greater(values[j], values[j + 1]):
                raise ValueError(
                    "Adjusted logits must descend exactly"
                )

        prediction = 1 + sum(
            value[0] > 0 for value in values
        )

        correctness[i] = prediction == int(y[i])

        if not correctness[i]:
            continue

        distance = minimum_ratio([
            absolute_ratio(v) for v in values
        ])

        gradient = binary_ratio(g[i])

        for j, radius in enumerate(radius_ratios):

            threshold = multiply_ratio(
                radius, gradient
            )

            flags[i, j] = greater(
                distance, threshold
            )

    return correctness, flags
