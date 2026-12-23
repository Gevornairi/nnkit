"""Cosine classifier: cosines between normalised inputs and normalised class weights."""

import math

from ..base.backend import Array, grad_enabled, uniform, xp
from ..base.module import Module
from ..base.param import Param


class CosineLinear(Module):
    """``cos = (x / |x|) @ (W / |W|_col)``: (..., d_in) -> (..., n_classes), each in [-1, 1].

    The head of a margin loss (ArcFace, AdaFace; ``nnkit.losses``): each
    column of ``W`` (d_in, n_classes) is a class centre on the unit sphere.
    ``norms`` keeps the inputs' lengths from the last ``forward`` (...,),
    which AdaFace reads as image quality; no gradient flows through them.
    """

    def __init__(self, d_in: int, n_classes: int, eps: float = 1e-6) -> None:
        super().__init__()
        limit = math.sqrt(6.0 / (d_in + n_classes))
        self.weight = Param(uniform(-limit, limit, (d_in, n_classes)))
        self.register_params(self.weight)
        self.eps = eps
        self.norms: Array | None = None
        self._cache: tuple[Array, Array, Array, Array] | None = None

    def forward(self, x: Array) -> Array:
        norms = xp.sqrt((x * x).sum(axis=-1, keepdims=True) + self.eps)
        u = x / norms
        w = self.weight.value
        w_norms = xp.sqrt((w * w).sum(axis=0, keepdims=True) + self.eps)
        v = w / w_norms
        self.norms = norms[..., 0]
        self._cache = (u, norms, v, w_norms) if grad_enabled() else None

        return u @ v

    def backward(self, d_cos: Array) -> Array:
        """W.grad += the gradient through the columns' normalisation; returns dx."""
        if self._cache is None:
            raise RuntimeError("backward() called before forward()")
        u, norms, v, w_norms = self._cache
        n = v.shape[-1]
        d_u = d_cos @ v.T
        d_v = u.reshape(-1, u.shape[-1]).T @ d_cos.reshape(-1, n)
        # through y = z / |z|: dz = (dy - y * sum(dy * y)) / |z|, rows for x, columns for W
        self.weight.grad += (d_v - v * (d_v * v).sum(axis=0, keepdims=True)) / w_norms

        return (d_u - u * (d_u * u).sum(axis=-1, keepdims=True)) / norms
