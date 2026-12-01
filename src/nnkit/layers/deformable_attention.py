"""Single-scale deformable cross-attention (Deformable DETR; the decoder of LW-DETR)."""

import math

import numpy as np

from ..activations.softmax import softmax, softmax_backward
from ..base.backend import BACKEND, INT, Array, asarray, grad_enabled, scatter_add, xp
from ..base.module import Module
from .linear import Linear


class DeformableAttention(Module):
    """Each query reads a few bilinearly sampled points per head of a feature map.

    Instead of attending to every position, each head of each query predicts
    ``n_points`` offsets around its reference point and a softmax weight for
    each, samples the projected value map there (bilinear, zero outside the
    map, as ``grid_sample`` with ``align_corners=False``), and sums. One
    feature scale, as in LW-DETR's small models (Zhu et al., 2021; Chen et
    al., 2024).

    forward(query (B, Q, d), reference (B, Q, 2) centres or (B, Q, 4) boxes
    (cx, cy, w, h), in [0, 1] of the map; value (B, H * W, d), row-major;
    shape (H, W)) -> (B, Q, d). With centres the offsets are in feature-map
    cells; with boxes they are fractions of the box's half size per point, so
    the samples spread with the box. backward(dy) -> (d_query, d_reference,
    d_value). The forward never copies to the host, so it compiles.
    """

    def __init__(self, d_model: int, n_heads: int = 8, n_points: int = 4) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} must divide by n_heads={n_heads}")
        self.d_model, self.n_heads, self.n_points = d_model, n_heads, n_points
        self.value_proj = Linear(d_model, d_model, bias=True)
        self.offsets = Linear(d_model, n_heads * n_points * 2, bias=True)
        self.weights = Linear(d_model, n_heads * n_points, bias=True)
        self.out_proj = Linear(d_model, d_model, bias=True)
        self.register_modules(
            self.value_proj, self.offsets, self.weights, self.out_proj
        )
        # Deformable DETR's start: offsets don't depend on the query yet; head h
        # looks in direction 2 pi h / n_heads, its points 1, 2, ... cells out;
        # every point weighs the same
        self.offsets.weight.value = xp.zeros_like(self.offsets.weight.value)
        angle = 2.0 * math.pi * np.arange(n_heads) / n_heads
        direction = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
        direction /= np.abs(direction).max(axis=-1, keepdims=True)
        grid = direction[:, None, :] * np.arange(1, n_points + 1)[None, :, None]
        bias = self.offsets.bias
        assert bias is not None
        bias.value = asarray(grid.reshape(-1), bias.value.dtype)
        self.weights.weight.value = xp.zeros_like(self.weights.weight.value)
        self._cache = None

    def forward(
        self, query: Array, reference: Array, value: Array, shape: tuple[int, int]
    ) -> Array:
        b, q, d = query.shape
        h, w = shape
        nh, npt = self.n_heads, self.n_points
        dh = d // nh
        v = self.value_proj.forward(value).reshape(b, h * w, nh, dh)
        v = xp.transpose(v, (0, 2, 1, 3)).reshape(
            b * nh * h * w, dh
        )  # rows: batch, head, y, x
        off = self.offsets.forward(query).reshape(b, q, nh, npt, 2)
        if reference.shape[-1] == 2:
            cell = asarray([1.0 / w, 1.0 / h], off.dtype)  # offsets in cells
            loc = reference[:, :, None, None, :] + off * cell
        else:
            half = reference[:, :, None, None, 2:] * (0.5 / npt)  # in half box sizes
            loc = reference[:, :, None, None, :2] + off * half
        attn = softmax(self.weights.forward(query).reshape(b, q, nh, npt), axis=-1)

        # pixel coordinates: cell i spans [i, i + 1) of the map, its centre at i + 0.5
        px, py = loc[..., 0] * w - 0.5, loc[..., 1] * h - 0.5
        x0, y0 = xp.floor(px), xp.floor(py)
        fx, fy = px - x0, py - y0
        head = (
            xp.arange(b)[:, None, None, None] * nh + xp.arange(nh)[None, None, :, None]
        )
        corners = []  # (rows of v, bilinear weight, inside the map) per corner
        for cx, cy, cw in (
            (x0, y0, (1.0 - fx) * (1.0 - fy)),
            (x0 + 1.0, y0, fx * (1.0 - fy)),
            (x0, y0 + 1.0, (1.0 - fx) * fy),
            (x0 + 1.0, y0 + 1.0, fx * fy),
        ):
            inside = (cx >= 0) & (cx <= w - 1) & (cy >= 0) & (cy <= h - 1)
            cell_index = xp.clip(cy, 0, h - 1).astype(INT) * w + xp.clip(
                cx, 0, w - 1
            ).astype(INT)
            rows = (head * (h * w) + cell_index).reshape(-1)
            if BACKEND == "mlx":  # integer positions: no gradient (for MLX autodiff)
                rows = xp.stop_gradient(rows)
            inside = xp.where(inside, 1.0, 0.0).astype(cw.dtype)
            corners.append((rows, cw * inside, inside))
        sampled = 0.0
        for rows, weight, _ in corners:
            sampled = sampled + weight[..., None] * xp.take(v, rows, axis=0).reshape(
                b, q, nh, npt, dh
            )
        heads = (attn[..., None] * sampled).sum(axis=3)  # (b, q, nh, dh)
        out = self.out_proj.forward(heads.reshape(b, q, d))
        self._cache = (
            (reference, off, attn, sampled, v, corners, fx, fy, (b, q, h, w))
            if grad_enabled()
            else None
        )
        return out

    def backward(self, dy: Array) -> tuple[Array, Array, Array]:
        if self._cache is None:
            raise RuntimeError("backward() called before forward()")
        reference, off, attn, sampled, v, corners, fx, fy, (b, q, h, w) = self._cache
        nh, npt = self.n_heads, self.n_points
        dh = v.shape[-1]

        d_heads = self.out_proj.backward(dy).reshape(b, q, nh, 1, dh)
        d_attn = (d_heads * sampled).sum(axis=-1)
        d_sampled = attn[..., None] * d_heads  # (b, q, nh, npt, dh)
        flat = d_sampled.reshape(-1, dh)
        d_v = xp.zeros_like(v)
        d_w = []  # the loss's gradient w.r.t. each corner's bilinear weight
        for rows, weight, inside in corners:
            d_v = scatter_add(d_v, rows, weight.reshape(-1, 1) * flat)
            corner = xp.take(v, rows, axis=0).reshape(d_sampled.shape)
            d_w.append((d_sampled * corner).sum(axis=-1) * inside)
        d00, d10, d01, d11 = d_w
        d_fx = (d10 - d00) * (1.0 - fy) + (d11 - d01) * fy
        d_fy = (d01 - d00) * (1.0 - fx) + (d11 - d10) * fx
        d_loc = xp.stack([d_fx * w, d_fy * h], axis=-1)  # (b, q, nh, npt, 2)

        if reference.shape[-1] == 2:
            d_off = d_loc * asarray([1.0 / w, 1.0 / h], d_loc.dtype)
            d_ref = d_loc.sum(axis=(2, 3))
        else:
            half = reference[:, :, None, None, 2:] * (0.5 / npt)
            d_off = d_loc * half
            d_size = (d_loc * off).sum(axis=(2, 3)) * (0.5 / npt)
            d_ref = xp.concatenate([d_loc.sum(axis=(2, 3)), d_size], axis=-1)

        d_logits = softmax_backward(attn, d_attn, axis=-1)
        d_query = self.offsets.backward(d_off.reshape(b, q, nh * npt * 2))
        d_query = d_query + self.weights.backward(d_logits.reshape(b, q, nh * npt))
        d_v = xp.transpose(d_v.reshape(b, nh, h * w, dh), (0, 2, 1, 3))
        d_value = self.value_proj.backward(d_v.reshape(b, h * w, nh * dh))
        return d_query, d_ref, d_value
