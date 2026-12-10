"""Root-mean-square layer normalisation."""

from ..base.backend import Array, grad_enabled, xp
from ..base.module import Module
from ..base.param import Param


class RMSNorm(Module):
    """``y = gain * x / sqrt(mean(x^2) + eps)`` over the last axis.

    LayerNorm without the mean subtraction and the bias; ``gain`` starts at 1.
    With ``gain=False`` there is no parameter and outputs have norm ``sqrt(d)``
    (Llama 4's QK-Norm, which it calls L2Norm). With ``gain``, an input whose
    last axis isn't ``d_model`` is refused (with 1 it would broadcast silently);
    without, nothing depends on ``d_model`` and any size works.
    """

    def __init__(self, d_model: int, eps: float = 1e-6, gain: bool = True) -> None:
        super().__init__()
        self.d_model = d_model
        self.gain = Param(xp.ones(d_model)) if gain else None
        if self.gain is not None:
            self.register_params(self.gain)
        self.eps = eps
        self._cache: tuple[Array, Array] | None = None  # (x_hat, 1/rms)

    def forward(self, x: Array) -> Array:
        if self.gain is not None and x.shape[-1] != self.d_model:
            raise ValueError(
                f"RMSNorm({self.d_model}) got {x.shape[-1]} features (input shape {tuple(x.shape)})"
            )
        inv_rms = 1.0 / xp.sqrt((x * x).mean(axis=-1, keepdims=True) + self.eps)
        x_hat = x * inv_rms
        self._cache = (x_hat, inv_rms) if grad_enabled() else None

        return x_hat if self.gain is None else self.gain.value * x_hat

    def backward(self, dy: Array) -> Array:
        """dx = (dx_hat - x_hat * mean(dx_hat * x_hat)) / rms, with dx_hat = dy * gain."""
        if self._cache is None:
            raise RuntimeError("backward() called before forward()")

        x_hat, inv_rms = self._cache
        if self.gain is None:
            dx_hat = dy
        else:
            dim = x_hat.shape[-1]
            self.gain.grad += (dy * x_hat).reshape(-1, dim).sum(axis=0)
            dx_hat = dy * self.gain.value
        dx = inv_rms * (dx_hat - x_hat * (dx_hat * x_hat).mean(axis=-1, keepdims=True))

        return dx
