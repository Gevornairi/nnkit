"""2-D convolution, channels-last, any kernel, stride and zero padding."""

from ..base.backend import Array, grad_enabled, xp
from ..base.module import Module
from .linear import Linear


class Conv2d(Module):
    """``kernel`` x ``kernel`` convolution with ``stride`` and zero ``padding`` (default ``kernel // 2``).

    Written as im2col and a Linear layer: the ``kernel * kernel`` shifted
    (and strided) views of the padded image are concatenated along channels
    and projected, so it runs on every backend with one matmul. The weight is
    (kernel * kernel * c_in, c_out), rows in (row, column, channel) order,
    the same as ``PatchEmbedding``'s: with kernel = stride = p and no padding
    the two give the same output from the same weights. Glorot-uniform init
    and an optional bias, as ``Linear``. The im2col copy holds ``kernel**2``
    times the input; fine for stems and small branches, not for wide maps.

    Shapes: (batch, H, W, c_in) -> (batch, H', W', c_out), with
    H' = (H + 2 * padding - kernel) // stride + 1 (and W' alike).
    backward(dy) accumulates the weight's gradient and returns d_input.
    """

    def __init__(
        self,
        c_in: int,
        c_out: int,
        kernel: int = 3,
        stride: int = 1,
        padding: int | None = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.c_in, self.kernel, self.stride = c_in, kernel, stride
        self.padding = kernel // 2 if padding is None else padding
        self.proj = Linear(kernel * kernel * c_in, c_out, bias=bias)
        self.register_modules(self.proj)
        self._shape: tuple[int, ...] | None = None  # input shape, for backward

    def out_size(self, h: int, w: int) -> tuple[int, int]:
        k, s, p = self.kernel, self.stride, self.padding
        return (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1

    def forward(self, x: Array) -> Array:
        b, h, w, c = x.shape
        if c != self.c_in:
            raise ValueError(f"expected {self.c_in} channels, got {c}")
        k, s, p = self.kernel, self.stride, self.padding
        ho, wo = self.out_size(h, w)
        if ho < 1 or wo < 1:
            raise ValueError(f"image {h}x{w} is smaller than the kernel {k}")
        if p:
            x = xp.pad(x, [(0, 0), (p, p), (p, p), (0, 0)])
        views = [
            x[:, i : i + s * (ho - 1) + 1 : s, j : j + s * (wo - 1) + 1 : s]
            for i in range(k)
            for j in range(k)
        ]
        self._shape = (b, h, w, c) if grad_enabled() else None
        return self.proj.forward(xp.concatenate(views, axis=-1) if k > 1 else views[0])

    def backward(self, dy: Array) -> Array:
        """Each view's gradient goes back to its strided positions in the padded image; returns d_input."""
        if self._shape is None:
            raise RuntimeError("backward() called before forward()")
        b, h, w, c = self._shape
        k, s, p = self.kernel, self.stride, self.padding
        ho, wo = dy.shape[1], dy.shape[2]
        hp, wp = h + 2 * p, w + 2 * p
        span_h, span_w = s * (ho - 1) + 1, s * (wo - 1) + 1
        d_cols = self.proj.backward(dy)
        d_padded = None
        for n in range(k * k):
            i, j = divmod(n, k)
            d = d_cols[..., n * c : (n + 1) * c]
            if s > 1:  # back onto every s-th position: zeros in between
                d = xp.pad(
                    d.reshape(b, ho, 1, wo, 1, c),
                    [(0, 0), (0, 0), (0, s - 1), (0, 0), (0, s - 1), (0, 0)],
                ).reshape(b, ho * s, wo * s, c)[:, :span_h, :span_w]
            d = xp.pad(d, [(0, 0), (i, hp - i - span_h), (j, wp - j - span_w), (0, 0)])
            d_padded = d if d_padded is None else d_padded + d
        assert d_padded is not None
        return d_padded[:, p : p + h, p : p + w]
