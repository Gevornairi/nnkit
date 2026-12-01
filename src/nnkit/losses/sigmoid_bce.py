"""Binary cross-entropy on sigmoid outputs, with soft targets, weights and a mask, and its gradient."""

from ..activations.sigmoid import sigmoid
from ..base.backend import DTYPE, Array, xp


def _bce(logits: Array, targets: Array) -> Array:
    """Binary cross-entropy of sigmoid(logits), computed without overflow."""
    return (
        xp.maximum(logits, 0.0) - logits * targets + xp.log1p(xp.exp(-xp.abs(logits)))
    )


def sigmoid_bce(
    logits: Array,
    targets: Array,
    weights: Array | None = None,
    mask: Array | None = None,
) -> tuple[Array, Array]:
    """``sum(weights * BCE(sigmoid(logits), targets))`` where ``mask``, and its gradient.

    Targets may be soft: IoU-aware BCE, varifocal and MAL losses set them from
    each box's IoU. ``targets`` and ``weights`` are constants (no gradient
    flows into them). ``mask`` (bool, same shape) leaves out entries whose
    label is unknown, such as classes an Open Images image wasn't checked for.
    logits, targets (..., C) -> (0-d loss, d_logits).
    """
    w = 1.0 if weights is None else weights
    if mask is not None:
        w = xp.where(mask, w, 0.0)
    loss = (w * _bce(logits, targets)).sum()
    return loss, (w * (sigmoid(logits) - targets)).astype(DTYPE)
