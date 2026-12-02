"""Stochastic depth (drop path)."""

from ..base.backend import Array, grad_enabled, keep_mask
from ..base.module import Module


class DropPath(Module):
    """Drop a whole residual branch for each sample with probability ``p`` (Huang et al., 2016).

    Applied to the branch before the residual add (``x + DropPath(f(x))``):
    each sample's branch output is zeroed or scaled by 1/(1-p), so the
    expected output is unchanged. Identity in eval mode or with p = 0.
    Shapes: (batch, ...) -> the same.
    """

    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"drop path p must be in [0, 1), got {p}")
        self.p = p
        self._mask = None  # (batch, 1, ..., 1) scaled keep-mask, None if not kept
        # the last forward was the identity and kept for backward
        self._identity = False

    def forward(self, x: Array) -> Array:
        keep = grad_enabled()
        if not self.training or self.p == 0.0:
            self._mask, self._identity = None, keep

            return x

        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = keep_mask(1.0 - self.p, shape) * (1.0 / (1.0 - self.p))
        self._mask, self._identity = (mask if keep else None), False

        return x * mask

    def backward(self, dy: Array) -> Array:
        """Same per-sample mask as the forward pass."""
        if self._identity:
            return dy
        if self._mask is None:
            raise RuntimeError("backward() called before forward()")

        return dy * self._mask
