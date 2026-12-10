"""Batch normalisation."""

from ..base.backend import DTYPE, Array, grad_enabled, xp
from ..base.buffer import Buffer
from ..base.module import Module
from ..base.param import Param


class BatchNorm(Module):
    """``y = gain * (x - mean) / sqrt(var + eps) + bias`` per feature (the last axis).

    In training mode ``mean`` and ``var`` are the batch's, over every axis but
    the last (so (N, d) and (B, T, d) inputs both work, every row one sample),
    and each forward moves the running statistics towards them:
    ``running = (1 - momentum) * running + momentum * batch``, with the
    variance unbiased (n / (n - 1)) as in PyTorch's ``BatchNorm1d``. In eval
    mode the running statistics are used instead and nothing is updated.

    The update happens in every training-mode forward, ``no_grad`` included,
    so a model that runs the same batch twice in one step (a recompute) should
    call the layer once, or put it in eval mode for the other call.

    The running statistics are ``Buffer``s: saved by ``Module.state``,
    restored by ``load_state`` and carried in and out of ``compile_fn``.
    ``gain`` starts at 1 and ``bias`` at 0; ``affine=False`` drops both.
    An input whose last axis isn't ``d_model`` is refused (it would otherwise
    broadcast silently against the per-feature statistics when it is 1).
    """

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
    ) -> None:
        super().__init__()
        if not 0.0 <= momentum <= 1.0:
            raise ValueError(f"momentum must be in [0, 1], got {momentum}")
        self.d_model = d_model
        self.affine = affine
        if affine:
            self.gain = Param(xp.ones(d_model))
            self.bias = Param(xp.zeros(d_model))
            self.register_params(self.gain, self.bias)
        self.running_mean = Buffer(xp.zeros(d_model, dtype=DTYPE))
        self.running_var = Buffer(xp.ones(d_model, dtype=DTYPE))
        self.register_buffers(self.running_mean, self.running_var)
        self.eps = eps
        self.momentum = momentum
        # (x_hat, 1/std, whether the statistics were the batch's)
        self._cache: tuple[Array, Array, bool] | None = None

    def forward(self, x: Array) -> Array:
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"{type(self).__name__}({self.d_model}) got {x.shape[-1]} features "
                f"(input shape {tuple(x.shape)})"
            )
        dim = x.shape[-1]
        if self.training:
            n = x.size // dim
            if n < 2:
                raise ValueError(
                    "BatchNorm in training mode needs more than one row per feature"
                )
            flat = x.reshape(-1, dim)
            mean = flat.mean(axis=0)
            centered = x - mean
            var = (centered * centered).reshape(-1, dim).mean(axis=0)
            m = self.momentum
            self.running_mean.value = (1 - m) * self.running_mean.value + m * mean
            self.running_var.value = (1 - m) * self.running_var.value + m * var * (
                n / (n - 1)
            )
        else:
            centered = x - self.running_mean.value
            var = self.running_var.value
        inv_std = 1.0 / xp.sqrt(var + self.eps)
        x_hat = centered * inv_std
        self._cache = (x_hat, inv_std, self.training) if grad_enabled() else None

        if not self.affine:
            return x_hat
        return self.gain.value * x_hat + self.bias.value

    def backward(self, dy: Array) -> Array:
        """With the batch's statistics, ``dx = (dx_hat - mean(dx_hat) - x_hat * mean(dx_hat * x_hat)) / std``,
        the means over the batch (every axis but the last), ``dx_hat = dy * gain``; with the
        running statistics, ``dx = dx_hat / std``."""

        if self._cache is None:
            raise RuntimeError("backward() called before forward()")

        x_hat, inv_std, batch = self._cache
        dim = x_hat.shape[-1]
        if self.affine:
            self.gain.grad += (dy * x_hat).reshape(-1, dim).sum(axis=0)
            self.bias.grad += dy.reshape(-1, dim).sum(axis=0)
            dx_hat = dy * self.gain.value
        else:
            dx_hat = dy
        if not batch:
            return dx_hat * inv_std

        mean_dx_hat = dx_hat.reshape(-1, dim).mean(axis=0)
        mean_dx_hat_x_hat = (dx_hat * x_hat).reshape(-1, dim).mean(axis=0)

        return inv_std * (dx_hat - mean_dx_hat - x_hat * mean_dx_hat_x_hat)
