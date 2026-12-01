"""RetinaNet's focal loss on sigmoid outputs, and its gradient."""

from ..activations.sigmoid import sigmoid
from ..base.backend import DTYPE, Array, xp
from .sigmoid_bce import _bce


def sigmoid_focal_loss(
    logits: Array,
    targets: Array,
    alpha: float = 0.25,
    gamma: float = 2.0,
    mask: Array | None = None,
) -> tuple[Array, Array]:
    """RetinaNet's focal loss summed where ``mask``, and its gradient (Lin et al., 2017).

    ``alpha_t * (1 - p_t)^gamma * BCE`` with ``p_t = p t + (1 - p)(1 - t)``
    and ``alpha_t = alpha t + (1 - alpha)(1 - t)``; ``alpha`` < 0 drops the
    alpha weighting. Targets are 0/1 or soft; ``gamma`` >= 1.
    logits, targets (..., C) -> (0-d loss, d_logits).
    """
    p = sigmoid(logits)
    ce = _bce(logits, targets)
    p_t = p * targets + (1.0 - p) * (1.0 - targets)
    modulator = (1.0 - p_t) ** gamma
    a = alpha * targets + (1.0 - alpha) * (1.0 - targets) if alpha >= 0 else 1.0
    if mask is not None:
        a = xp.where(mask, a, 0.0)
    loss = (a * ce * modulator).sum()
    d_p_t = (2.0 * targets - 1.0) * p * (1.0 - p)
    d_modulator = -gamma * (1.0 - p_t) ** (gamma - 1.0) * d_p_t
    d_logits = a * ((p - targets) * modulator + ce * d_modulator)
    return loss, d_logits.astype(DTYPE)
