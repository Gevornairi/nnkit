"""L1 loss on box coordinates, and its gradient."""

from ..base.backend import DTYPE, Array, xp


def box_l1_loss(pred: Array, target: Array) -> tuple[Array, Array]:
    """``sum |pred - target|`` over boxes and coordinates, and its gradient w.r.t. ``pred``."""
    gap = pred - target
    return xp.abs(gap).sum(), xp.sign(gap).astype(DTYPE)
