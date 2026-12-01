"""Check no_grad: inference keeps nothing for backward and changes no output.

python -m tests.no_grad_check

Every layer that caches for its backward runs forward twice on the same input,
normally and inside no_grad: the outputs must match, nothing may stay cached
after the no_grad forward (so the memory is freed), a backward after it must
raise instead of using stale activations, and outside no_grad training works
as before. Exits non-zero if any check fails.
"""

import numpy as np

from nnkit.base import (
    asarray,
    grad_enabled,
    no_grad,
    normal,
    seed,
    to_numpy,
    uniform,
)
from nnkit.layers import (
    DeformableAttention,
    Embedding,
    GELUFeedForward,
    L2Norm,
    LayerNorm,
    LayerScale,
    Linear,
    MoEFeedForward,
    MultiHeadAttention,
    RMSNorm,
    SwiGLUFeedForward,
    TiedProjection,
)

D = 16
# where layers keep what backward needs, and attention's probabilities for plotting
CACHES = ("_x", "_cache", "_gate_cache", "attn_weights")


def cases():
    seed(0)
    one = lambda m, x: m.forward(x)
    boxes, value = uniform(0.2, 0.8, (2, 5, 4)), normal(1.0, (2, 6, D))  # 2 x 3 map
    return [
        ("Linear", Linear(D, D, bias=True), one),
        ("LayerScale", LayerScale(D, init=0.5), one),
        ("RMSNorm", RMSNorm(D), one),
        ("LayerNorm", LayerNorm(D), one),
        ("L2Norm", L2Norm(), one),
        ("SwiGLUFeedForward", SwiGLUFeedForward(D, 32, 0.0), one),
        ("GELUFeedForward", GELUFeedForward(D, 32), one),
        ("MoEFeedForward", MoEFeedForward(D, 4, 32, top_k=2, dropout=0.0), one),
        ("TiedProjection", TiedProjection(Embedding(32, D)), one),
        (
            "DeformableAttention",
            DeformableAttention(D, 4, 2),
            lambda m, x: m.forward(x, boxes, value, (2, 3)),
        ),
        (
            "MultiHeadAttention",
            MultiHeadAttention(D, 4, 0.0, None, qk_norm=True, gate="elementwise"),
            lambda m, x: m.forward(x, x),
        ),
    ]


def cached(module) -> list[str]:
    """The backward caches still held anywhere in ``module``."""
    return [
        f"{type(m).__name__}.{a}"
        for m in module.modules()
        for a in CACHES
        if getattr(m, a, None) is not None
    ]


def check_layer(name: str, module, run) -> None:
    module.eval()
    x = normal(1.0, (2, 5, D))
    plain = to_numpy(run(module, x))
    assert cached(module), f"{name}: a normal forward should cache"
    with no_grad():
        out = to_numpy(run(module, x))
    np.testing.assert_allclose(out, plain, rtol=0, atol=1e-6, err_msg=name)
    assert not cached(module), f"{name} still holds {cached(module)}"
    dy = asarray(np.ones_like(plain))
    try:
        module.backward(dy)
        raise AssertionError(f"{name}: backward after a no_grad forward ran")
    except RuntimeError:
        pass
    run(module, x)  # outside no_grad, training works as before
    module.zero_grad()
    module.backward(dy)


def check_flag() -> None:
    """Nests, and restores the setting on exit, also after an exception."""
    assert grad_enabled()
    with no_grad():
        assert not grad_enabled()
        with no_grad():
            assert not grad_enabled()
        assert not grad_enabled()
    assert grad_enabled()
    try:
        with no_grad():
            raise KeyError("inside")
    except KeyError:
        pass
    assert grad_enabled()


def main() -> int:
    ok = True
    checks = [(f"check_layer[{n}]", check_layer, (n, m, r)) for n, m, r in cases()]
    checks.append(("check_flag", check_flag, ()))
    for name, check, args in checks:
        try:
            check(*args)
            print(f"{name}: ok")
        except Exception as e:  # noqa: BLE001 - report every failing check
            ok = False
            print(f"{name}: FAIL {type(e).__name__}: {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
