"""Check BatchNorm's statistics, running statistics, modes, checkpoints and compile_fn.

python -m tests.batchnorm_check
NNKIT_BACKEND=numpy NNKIT_DTYPE=float64 python -m tests.batchnorm_check

Training mode normalises by the batch's statistics over every axis but the
last and moves the running statistics by ``momentum`` (variance unbiased),
as written out in NumPy here; eval mode uses the running statistics and
updates nothing; no_grad changes no output, still updates in training mode
and keeps nothing for backward; ``state`` / ``load_state`` carry the running
statistics; a one-row batch in training mode, a bad momentum and an input
with the wrong number of features (1 included) are refused in both modes.
On MLX, ``compile_fn`` gives the plain output, gradients and running
statistics in training and eval mode, and the running statistics carry from
one compiled call to the next. Exits non-zero if any check fails.
"""

import numpy as np

from nnkit.base import BACKEND, DTYPE, compile_fn, no_grad, normal, seed, to_numpy, xp
from nnkit.layers import BatchNorm

D = 6
TOL = (
    {"rtol": 1e-12, "atol": 1e-12}
    if to_numpy(xp.zeros(1, dtype=DTYPE)).dtype == np.float64
    else {"rtol": 1e-5, "atol": 1e-6}
)


def layer(affine: bool = True) -> BatchNorm:
    """A BatchNorm with random gain and bias."""
    seed(0)
    bn = BatchNorm(D, momentum=0.2, affine=affine)
    for p in bn.parameters():
        p.value = p.value + normal(0.3, p.shape)
    return bn


def batch(shape=(4, 5, D)):
    return normal(1.0, shape) * 2.0 + 0.7


def reference(x: np.ndarray, bn: BatchNorm, mean, var) -> np.ndarray:
    y = (x - mean) / np.sqrt(var + bn.eps)
    if bn.affine:
        y = to_numpy(bn.gain.value) * y + to_numpy(bn.bias.value)
    return y


def check_training() -> None:
    """The batch's statistics over every axis but the last, and two running updates."""
    for affine in (True, False):
        bn = layer(affine)
        rm, rv = np.zeros(D), np.ones(D)
        for _ in range(2):
            x = batch()
            xn = to_numpy(x).reshape(-1, D)
            mean, var = xn.mean(0), xn.var(0)
            y = bn.forward(x)
            np.testing.assert_allclose(
                to_numpy(y).reshape(-1, D), reference(xn, bn, mean, var), **TOL
            )
            n = xn.shape[0]
            rm = 0.8 * rm + 0.2 * mean
            rv = 0.8 * rv + 0.2 * var * n / (n - 1)
            np.testing.assert_allclose(to_numpy(bn.running_mean.value), rm, **TOL)
            np.testing.assert_allclose(to_numpy(bn.running_var.value), rv, **TOL)


def check_shapes() -> None:
    """(B, T, d) is the same as its (B * T, d) rows."""
    a, b = layer(), layer()
    x = batch()
    np.testing.assert_allclose(
        to_numpy(a.forward(x)).reshape(-1, D),
        to_numpy(b.forward(x.reshape(-1, D))),
        **TOL,
    )
    np.testing.assert_allclose(
        to_numpy(a.running_var.value), to_numpy(b.running_var.value), **TOL
    )


def check_eval() -> None:
    """Eval mode uses the running statistics and changes none of them."""
    bn = layer()
    bn.forward(batch())
    rm, rv = to_numpy(bn.running_mean.value), to_numpy(bn.running_var.value)
    bn.eval()
    x = batch((3, D))
    y = to_numpy(bn.forward(x))
    np.testing.assert_allclose(y, reference(to_numpy(x), bn, rm, rv), **TOL)
    np.testing.assert_array_equal(to_numpy(bn.running_mean.value), rm)
    np.testing.assert_array_equal(to_numpy(bn.running_var.value), rv)
    bn.forward(batch((1, D)))  # one row is fine in eval mode


def check_no_grad() -> None:
    """Same output, the same running update, and nothing kept for backward."""
    a, b = layer(), layer()
    x = batch()
    y = a.forward(x)
    with no_grad():
        y_ng = b.forward(x)
    np.testing.assert_array_equal(to_numpy(y), to_numpy(y_ng))
    np.testing.assert_array_equal(
        to_numpy(a.running_mean.value), to_numpy(b.running_mean.value)
    )
    assert b._cache is None
    try:
        b.backward(xp.ones_like(y))
        raise AssertionError("backward after a no_grad forward did not raise")
    except RuntimeError:
        pass


def check_state() -> None:
    """The running statistics are saved and loaded (buffers b0, b1)."""
    a = layer()
    a.forward(batch())
    state = a.state()
    assert sorted(state) == ["b0", "b1", "p0", "p1"]
    b = BatchNorm(D, momentum=0.2)
    b.load_state(state)
    a.eval(), b.eval()
    x = batch((3, D))
    np.testing.assert_array_equal(to_numpy(a.forward(x)), to_numpy(b.forward(x)))
    assert sorted(BatchNorm(D, affine=False).state()) == ["b0", "b1"]


def _eval_layer() -> BatchNorm:
    bn = layer()
    bn.eval()
    return bn


def check_refused() -> None:
    """One row per feature in training mode, a momentum outside [0, 1], and a last axis
    that isn't D in either mode (1 would otherwise broadcast against the statistics)."""
    for bad in (
        lambda: layer().forward(batch((1, D))),
        lambda: BatchNorm(D, momentum=1.5),
        lambda: layer().forward(batch((10, 1))),
        lambda: layer(affine=False).forward(batch((10, 1))),
        lambda: layer().forward(batch((10, D + 1))),
        lambda: _eval_layer().forward(batch((10, 1))),
    ):
        try:
            bad()
            raise AssertionError("not refused")
        except ValueError:
            pass


def check_compiled() -> None:
    """Compiled forward + backward: the plain output, gradients and running statistics,
    in training and eval mode, two calls in a row."""
    dy = batch()
    for training in (True, False):
        results = []
        for compiled in (False, True):
            bn = layer()
            bn.train(training)

            def step(x, bn=bn):
                y = bn.forward(x)
                return y, bn.backward(dy)

            fn = compile_fn(step, bn) if compiled else step
            seed(7)
            outs = []
            for _ in range(2):
                bn.zero_grad()
                y, dx = fn(batch())
                outs.append(
                    [to_numpy(y), to_numpy(dx)]
                    + [to_numpy(p.grad) for p in bn.parameters()]
                    + [to_numpy(b.value) for b in bn.buffers()]
                )
            results.append(outs)
        for plain, comp in zip(*results, strict=True):
            for a, b in zip(plain, comp, strict=True):
                np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def main() -> int:
    ok = True
    checks = [
        check_training,
        check_shapes,
        check_eval,
        check_no_grad,
        check_state,
        check_refused,
    ]
    if BACKEND == "mlx":
        checks.append(check_compiled)
    for check in checks:
        try:
            check()
            print(f"[nnkit/{BACKEND}] {check.__name__}: ok")
        except Exception as e:  # noqa: BLE001 - report every failing check
            ok = False
            print(f"[nnkit/{BACKEND}] {check.__name__}: FAIL {type(e).__name__}: {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
