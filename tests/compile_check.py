"""Check compile_fn: compiled passes give the plain results and leave no stale state.

python -m tests.compile_check

A two-block pre-norm ViT stack (RMSNorm, QK-norm attention with an elementwise
gate and 2-D RoPE, LayerScale, DropPath, SwiGLU) runs forward + backward plain
and through compile_fn, and the outputs, gradients and max_score must match.
Then: DropPath draws new masks every call and seed() reproduces them; parameter
updates, new RoPE tables and new shapes reach later calls; gradients
accumulate; train, eval and no_grad each get the right graph; no layer keeps a
placeholder array, nor non-array state (dropout's identity marker,
PatchEmbedding's shape) that would let a later backward run; set_grid() or seed() inside a compiled function raise and
leave the model usable; MoE's dense dispatch and its load carry through.
MLX only: on NumPy and CuPy compile_fn returns the function unchanged.
Exits non-zero if any check fails.
"""

import numpy as np

from nnkit.base import (
    BACKEND,
    Module,
    compile_fn,
    no_grad,
    normal,
    seed,
    to_numpy,
    xp,
)
from nnkit.base.module import CACHE_ATTRS
from nnkit.layers import (
    Conv2d,
    DropPath,
    LayerNorm,
    LayerScale,
    MoEFeedForward,
    MultiHeadAttention,
    PatchEmbedding,
    RMSNorm,
    RoPE2D,
    SwiGLUFeedForward,
)

D, HEADS = 32, 4
TOL = {"rtol": 1e-5, "atol": 1e-6}


class Block(Module):
    """h = x + drop(ls(attn(norm(x)))); y = h + drop(ls(ffn(norm(h))))."""

    def __init__(self, rope: RoPE2D, drop: float) -> None:
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(D), RMSNorm(D)
        self.attn = MultiHeadAttention(
            D, HEADS, 0.0, rope, qk_norm=True, qk_norm_gain=True, gate="elementwise"
        )
        self.ls1, self.ls2 = LayerScale(D, 0.5), LayerScale(D, 0.5)
        self.drop1, self.drop2 = DropPath(drop), DropPath(drop)
        self.ffn = SwiGLUFeedForward(D, 48, 0.0)
        self.register_modules(
            self.norm1, self.attn, self.ls1, self.drop1,
            self.norm2, self.ffn, self.ls2, self.drop2,
        )  # fmt: skip

    def forward(self, x):
        n = self.norm1.forward(x)
        x = x + self.drop1.forward(self.ls1.forward(self.attn.forward(n, n)))
        return x + self.drop2.forward(
            self.ls2.forward(self.ffn.forward(self.norm2.forward(x)))
        )

    def backward(self, dy):
        d = dy + self.norm2.backward(
            self.ffn.backward(self.ls2.backward(self.drop2.backward(dy)))
        )
        d_q, d_kv = self.attn.backward(self.ls1.backward(self.drop1.backward(d)))
        return d + self.norm1.backward(d_q + d_kv)


class Net(Module):
    """Two blocks sharing one RoPE2D, which is not registered: only attention holds it."""

    def __init__(self, drop: float) -> None:
        super().__init__()
        self.rope = RoPE2D(D // HEADS)
        self.blocks = [Block(self.rope, drop) for _ in range(2)]
        self.norm = LayerNorm(D)
        self.register_modules(*self.blocks, self.norm)

    def forward(self, x):
        for b in self.blocks:
            x = b.forward(x)
        return self.norm.forward(x)

    def backward(self, dy):
        d = self.norm.backward(dy)
        for b in reversed(self.blocks):
            d = b.backward(d)
        return d


def setup(drop: float, grid: int = 3, scale: float = 1.0, batch: int = 2):
    seed(0)
    net = Net(drop)
    x, dy = data(grid, batch)
    net.rope.set_grid(grid, grid, 1, scale=(scale, scale))
    return net, x, dy


def data(grid: int, batch: int):
    t = 1 + grid * grid
    return normal(1.0, (batch, t, D)), normal(1.0, (batch, t, D))


def make_step(net: Net):
    def step(x, dy):
        out = net.forward(x)
        net.backward(dy)
        return out

    return step


def result(net: Net, out) -> dict:
    return {
        "out": to_numpy(out),
        "grads": [to_numpy(p.grad) for p in net.parameters()],
        "max_score": [to_numpy(b.attn.max_score) for b in net.blocks],
    }


def run(net: Net, fn, x, dy, key: int | None = 1, zero: bool = True) -> dict:
    if key is not None:
        seed(key)
    if zero:
        net.zero_grad()
    return result(net, fn(x, dy))


def assert_same(a: dict, b: dict, what: str) -> None:
    np.testing.assert_allclose(a["out"], b["out"], **TOL, err_msg=f"{what}: output")
    for i, (ga, gb) in enumerate(zip(a["grads"], b["grads"], strict=True)):
        np.testing.assert_allclose(ga, gb, **TOL, err_msg=f"{what}: grad {i}")
    for ma, mb in zip(a["max_score"], b["max_score"], strict=True):
        np.testing.assert_allclose(ma, mb, **TOL, err_msg=f"{what}: max_score")


def check_matches_plain() -> None:
    """Training mode with DropPath: outputs, gradients and max_score match."""
    net, x, dy = setup(drop=0.3)
    plain = run(net, make_step(net), x, dy)
    compiled = run(net, compile_fn(make_step(net), net), x, dy)
    assert_same(plain, compiled, "compiled vs plain")


def check_random() -> None:
    """New DropPath masks every call; the same seed gives the same masks again."""
    net, x, dy = setup(drop=0.5)
    step = compile_fn(make_step(net), net)
    a = run(net, step, x, dy, key=3)
    b = run(net, step, x, dy, key=None)
    c = run(net, step, x, dy, key=3)
    assert not np.allclose(a["out"], b["out"]), "two calls drew the same masks"
    assert_same(a, c, "same seed")


def check_params_updated() -> None:
    """An optimizer-style update between calls reaches the next call."""
    net, x, dy = setup(drop=0.0)
    step = compile_fn(make_step(net), net)
    run(net, step, x, dy)
    for p in net.parameters():
        p.value = p.value * 1.1 + 0.01
    assert_same(
        run(net, make_step(net), x, dy), run(net, step, x, dy), "after an update"
    )


def check_accumulate() -> None:
    """Gradients add up across calls, as across plain backwards."""
    net, x, dy = setup(drop=0.0)
    step = compile_fn(make_step(net), net)
    once = run(net, step, x, dy)
    twice = run(net, step, x, dy, zero=False)
    for g1, g2 in zip(once["grads"], twice["grads"], strict=True):
        np.testing.assert_allclose(2 * g1, g2, **TOL)


def check_tables_and_shapes() -> None:
    """New RoPE tables (box jitter) and new shapes are used, not the traced ones."""
    net, x, dy = setup(drop=0.0)
    step = compile_fn(make_step(net), net)
    plain = make_step(net)
    run(net, step, x, dy)
    for grid, scale, batch in ((3, 1.7, 2), (4, 0.6, 3), (3, 1.0, 2)):
        x, dy = data(grid, batch)
        net.rope.set_grid(grid, grid, 1, scale=(scale, scale))
        assert_same(
            run(net, plain, x, dy), run(net, step, x, dy), f"grid {grid}, scale {scale}"
        )


def check_nothing_left() -> None:
    """After a call every array on every layer is real, caches are gone, backward raises."""
    net, x, dy = setup(drop=0.3)
    step = compile_fn(make_step(net), net)
    run(net, step, x, dy)
    for m in net.modules():
        for name, v in vars(m).items():
            for leaf in v if isinstance(v, (list, tuple)) else (v,):
                if isinstance(leaf, xp.array):
                    to_numpy(leaf)  # a placeholder raises here
        for name in CACHE_ATTRS:
            assert getattr(m, name, None) is None, f"{type(m).__name__}.{name} kept"
    for p in net.parameters():
        to_numpy(p.value), to_numpy(p.grad)
    try:
        net.backward(dy)
        raise AssertionError("backward after a compiled call ran")
    except RuntimeError:
        pass


def check_non_array_state() -> None:
    """Non-array state a trace leaves is reset too: dropout's identity marker, PatchEmbedding's and Conv2d's shapes."""
    seed(0)
    x = normal(1.0, (2, 5, D))
    drop = DropPath(0.5)
    f = compile_fn(lambda t: drop.forward(t), drop)
    f(x)
    drop.eval()
    f(x)  # traces the eval graph, whose forward sets the identity marker
    drop.train()
    f(x)  # reuses the train graph: no Python forward runs to reset the marker
    assert drop._mask is None, f"DropPath._mask kept {drop._mask!r}"
    try:
        drop.backward(x)
        raise AssertionError("DropPath backward after a compiled call ran")
    except RuntimeError:
        pass
    patch = PatchEmbedding(2, 3, D)
    compile_fn(lambda t: patch.forward(t), patch)(normal(1.0, (2, 4, 4, 3)))
    assert patch._shape is None, f"PatchEmbedding._shape kept {patch._shape}"
    conv = Conv2d(3, D, 3, 2)
    compile_fn(lambda t: conv.forward(t), conv)(normal(1.0, (2, 4, 4, 3)))
    assert conv._shape is None, f"Conv2d._shape kept {conv._shape}"


def check_modes() -> None:
    """Train, eval and no_grad each compile their own graph."""
    net, x, dy = setup(drop=0.5)
    step = compile_fn(make_step(net), net)
    plain = make_step(net)
    assert_same(run(net, plain, x, dy), run(net, step, x, dy), "train")
    net.eval()
    assert_same(run(net, plain, x, dy), run(net, step, x, dy), "eval")
    forward = compile_fn(lambda x: net.forward(x), net)
    with no_grad():
        np.testing.assert_allclose(
            to_numpy(forward(x)), to_numpy(net.forward(x)), **TOL, err_msg="no_grad"
        )
    net.train()
    assert_same(run(net, plain, x, dy), run(net, step, x, dy), "train again")


def check_usable_after_error(what: str, fn_inside) -> None:
    net, x, dy = setup(drop=0.0)
    expected = run(net, make_step(net), x, dy)

    def bad(x, dy):
        fn_inside(net)
        return make_step(net)(x, dy)

    try:
        run(net, compile_fn(bad, net), x, dy)
        raise AssertionError(f"{what} inside a compiled function did not raise")
    except RuntimeError:
        pass
    assert_same(expected, run(net, make_step(net), x, dy), f"plain after {what}")


def check_set_grid_inside() -> None:
    check_usable_after_error("set_grid", lambda net: net.rope.set_grid(3, 3, 1))


def check_seed_inside() -> None:
    check_usable_after_error("seed", lambda net: seed(5))


def check_moe() -> None:
    """MoE with dense dispatch: same output, gradients and routing load."""
    seed(0)
    moe = MoEFeedForward(D, 4, 32, top_k=2, dropout=0.0, dispatch="dense")
    x, dy = data(3, 2)

    def step(x, dy):
        y = moe.forward(x)
        moe.backward(dy)
        return y

    results = []
    for fn in (step, compile_fn(step, moe)):
        moe.load = xp.zeros_like(moe.load)
        moe.zero_grad()
        y = fn(x, dy)
        results.append(
            (
                to_numpy(y),
                [to_numpy(p.grad) for p in moe.parameters()],
                to_numpy(moe.load),
            )
        )
    (ya, ga, la), (yb, gb, lb) = results
    np.testing.assert_allclose(ya, yb, **TOL)
    for a, b in zip(ga, gb, strict=True):
        np.testing.assert_allclose(a, b, **TOL)
    np.testing.assert_array_equal(la, lb)
    assert la.sum() > 0


def main() -> int:
    if BACKEND != "mlx":
        f = lambda: None
        assert compile_fn(f, Net(0.0)) is f
        print(f"compile_fn is a no-op on {BACKEND}: nothing else to check")
        return 0
    ok = True
    checks = [
        check_matches_plain,
        check_random,
        check_params_updated,
        check_accumulate,
        check_tables_and_shapes,
        check_nothing_left,
        check_non_array_state,
        check_modes,
        check_set_grid_inside,
        check_seed_inside,
        check_moe,
    ]
    for check in checks:
        try:
            check()
            print(f"{check.__name__}: ok")
        except Exception as e:  # noqa: BLE001 - report every failing check
            ok = False
            print(f"{check.__name__}: FAIL {type(e).__name__}: {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
