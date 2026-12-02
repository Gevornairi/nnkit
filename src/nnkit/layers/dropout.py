"""Inverted dropout."""

from ..base.backend import Array, grad_enabled, keep_mask
from ..base.module import Module


class Dropout(Module):
    """Zero each element with probability ``p`` during training.

    Kept elements are scaled by 1/(1-p) so the expected activation is the same
    in training and evaluation; in eval mode (or with p = 0) it is the identity.
    """

    def __init__(self, p: float = 0.1) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"dropout p must be in [0, 1), got {p}")
        self.p = p
        # scaled keep-mask of the last forward; 1.0 if it was the identity; None if nothing was kept
        self._mask: Array | float | None = None

    def forward(self, x: Array) -> Array:
        keep = grad_enabled()
        if not self.training or self.p == 0.0:
            self._mask = 1.0 if keep else None

            return x

        mask = keep_mask(1.0 - self.p, x.shape) * (1.0 / (1.0 - self.p))
        self._mask = mask if keep else None

        return x * mask

    def backward(self, dy: Array) -> Array:
        """Same mask as the forward pass: dropped elements get no gradient."""
        if self._mask is None:
            raise RuntimeError("backward() called before forward()")

        # an identity forward passes dy through without an extra multiply
        return dy if isinstance(self._mask, float) else dy * self._mask
