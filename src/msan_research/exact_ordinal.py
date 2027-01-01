
"""Opt-in experimental exact ordinal diagnostics.

Historical default evaluation remains unchanged.
This module compares stored binary64 quantities.
"""

from ._exact_ordinal_arithmetic import (
    evaluate as _exact
)

from ._hybrid_ordinal_arithmetic import (
    hybrid_evaluate as _hybrid
)


def evaluate(
    logits,
    labels,
    gradients,
    offsets=(0, 0, 0, 0),
    *,
    method="hybrid"
):

    if method == "exact":
        return _exact(
            logits, labels, gradients, offsets
        )

    if method == "hybrid":

        correct, flags, _ = _hybrid(
            logits,
            labels,
            gradients,
            offsets,
            _exact
        )

        return correct, flags

    raise ValueError(
        "Expected method exact or hybrid"
    )


def evaluate_with_telemetry(
    logits,
    labels,
    gradients,
    offsets=(0, 0, 0, 0)
):

    return _hybrid(
        logits,
        labels,
        gradients,
        offsets,
        _exact
    )
