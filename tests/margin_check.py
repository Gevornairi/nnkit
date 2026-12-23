"""Check the margin losses (ArcFace, AdaFace) and CosineLinear against their formulas, with numeric gradients.

NNKIT_BACKEND=numpy NNKIT_DTYPE=float64 python -m tests.margin_check   # the gradients
python -m tests.margin_check                                           # the formulas on MLX

Exits non-zero if any check fails.
"""

import math

import numpy as np

from nnkit.base import BACKEND, DTYPE, INT, Param, asarray, to_numpy, xp
from nnkit.layers import CosineLinear
from nnkit.losses import AdaFaceLoss, arcface_loss

RNG = np.random.default_rng(0)
F64 = DTYPE == xp.float64 if hasattr(xp, "float64") else False
TOL = 1e-9 if F64 else 2e-4


def ce(logits: np.ndarray, labels: np.ndarray) -> float:
    """Mean softmax cross-entropy in float64."""
    z = logits - logits.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_p[np.arange(len(labels)), labels].mean())


def cosines(b: int = 12, c: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Random cosines in (-1, 1) with labels; two true classes placed past pi - 0.5 (ArcFace's fallback)."""
    cos = RNG.uniform(-0.95, 0.95, (b, c))
    labels = RNG.integers(0, c, b)
    cos[0, labels[0]] = -0.95  # theta 2.82 > pi - 0.5
    cos[1, labels[1]] = -0.9
    cos[2, labels[2]] = 0.9
    return cos, labels


def run(fn, cos: np.ndarray, labels: np.ndarray):
    loss, d = fn(asarray(cos), asarray(labels, INT))
    return float(to_numpy(loss)), to_numpy(d).astype(np.float64)


def numeric(fn, cos: np.ndarray, labels: np.ndarray, h: float = 1e-6) -> np.ndarray:
    g = np.zeros_like(cos)
    for i in np.ndindex(cos.shape):
        up, down = cos.copy(), cos.copy()
        up[i] += h
        down[i] -= h
        g[i] = (run(fn, up, labels)[0] - run(fn, down, labels)[0]) / (2 * h)
    return g


def check_arcface() -> None:
    """s cos(theta + m) for the true class, cos - m sin m past pi - m, plain logits elsewhere; m = 0 is plain CE."""
    cos, labels = cosines()
    s, m = 64.0, 0.5
    want = s * cos.copy()
    for i, y in enumerate(labels):
        theta = math.acos(cos[i, y])
        want[i, y] = s * (
            math.cos(theta + m) if theta < math.pi - m else cos[i, y] - m * math.sin(m)
        )
    loss, _ = run(lambda c, y: arcface_loss(c, y, s, m), cos, labels)
    assert abs(loss - ce(want, labels)) < TOL * max(1.0, abs(loss)), (
        loss,
        ce(want, labels),
    )
    plain, _ = run(lambda c, y: arcface_loss(c, y, s, 0.0), cos, labels)
    assert abs(plain - ce(s * cos, labels)) < TOL * max(1.0, plain)
    for bad in (-0.1, 1.6):
        try:
            arcface_loss(asarray(cos), asarray(labels, INT), margin=bad)
        except ValueError:
            continue
        raise AssertionError(f"margin {bad} accepted")


def check_adaface() -> None:
    """s (cos(theta - m z) - (m z + m)) for the true class, z from the norms and the running statistics; z -1 is ArcFace, 0 CosFace."""
    cos, labels = cosines()
    norms = RNG.uniform(5, 40, len(labels))
    ada = AdaFaceLoss(scale=64.0, margin=0.4, h=0.333)
    ada.batch_mean, ada.batch_std = 20.0, 10.0
    loss, _ = run(lambda c, y: ada(c, asarray(norms), y, update=False), cos, labels)
    z = np.clip((np.clip(norms, 0.001, 100) - 20.0) / (10.0 + 1e-3) * 0.333, -1, 1)
    want = 64.0 * cos.copy()
    for i, y in enumerate(labels):
        theta = min(max(math.acos(cos[i, y]) - 0.4 * z[i], 1e-7), math.pi - 1e-7)
        want[i, y] = 64.0 * (math.cos(theta) - (0.4 * z[i] + 0.4))
    assert abs(loss - ce(want, labels)) < TOL * max(1.0, loss), (loss, ce(want, labels))
    # at z = -1 ArcFace's angular margin (inside pi - m), at z = 0 CosFace's
    inside = np.array([0.3, -0.2, 0.6, 0.1])
    lab = np.array([0, 1, 2, 3])
    c4 = np.full((4, 4), 0.05)
    c4[np.arange(4), lab] = inside
    low = AdaFaceLoss(margin=0.4, h=1.0)
    low.batch_mean, low.batch_std = 50.0, 1.0  # every norm far below: z = -1
    arc, _ = run(lambda c, y: arcface_loss(c, y, 64.0, 0.4), c4, lab)
    got, _ = run(
        lambda c, y: low(c, asarray(np.full(4, 10.0)), y, update=False), c4, lab
    )
    assert abs(got - arc) < TOL * max(1.0, arc), (got, arc)
    mid = AdaFaceLoss(margin=0.4)
    mid.batch_mean = 10.0  # norms at the mean: z = 0
    cosface = c4.copy()
    cosface[np.arange(4), lab] -= 0.4
    got, _ = run(
        lambda c, y: mid(c, asarray(np.full(4, 10.0)), y, update=False), c4, lab
    )
    assert abs(got - ce(64.0 * cosface, lab)) < TOL * max(1.0, got)


def check_running_stats() -> None:
    """Each training call moves mean and std (unbiased) by t_alpha first; update=False leaves them; state round-trips."""
    cos, labels = cosines()
    norms = RNG.uniform(5, 40, len(labels))
    ada = AdaFaceLoss(t_alpha=0.1)
    ada(asarray(cos), asarray(norms), asarray(labels, INT))
    mean = 0.1 * norms.mean() + 0.9 * 20.0
    std = 0.1 * norms.std(ddof=1) + 0.9 * 100.0
    assert abs(ada.batch_mean - mean) < 1e-4 and abs(ada.batch_std - std) < 1e-4, (
        ada.state()
    )
    before = ada.state()
    ada(asarray(cos), asarray(norms), asarray(labels, INT), update=False)
    assert ada.state() == before
    # the statistics move before this batch's margins use them (AdaFace's code)
    fresh = AdaFaceLoss(t_alpha=0.1)
    moved, _ = run(lambda c, y: fresh(c, asarray(norms), y), cos, labels)
    after, _ = run(lambda c, y: fresh(c, asarray(norms), y, update=False), cos, labels)
    assert moved == after, (moved, after)
    other = AdaFaceLoss()
    other.load_state(before)
    assert other.state() == before
    for bad in ({"margin": 2.0}, {"t_alpha": 0.0}, {"t_alpha": 1.5}):
        try:
            AdaFaceLoss(**bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} accepted")


def check_gradients() -> None:
    """d loss / d cos against central differences (float64): ArcFace either side of pi - m, AdaFace with clipped angles."""
    if not F64:
        print("  (gradients: run with NNKIT_BACKEND=numpy NNKIT_DTYPE=float64)")
        return
    cos, labels = cosines()
    for fn in (lambda c, y: arcface_loss(c, y, 16.0, 0.5),):
        _, got = run(fn, cos, labels)
        np.testing.assert_allclose(got, numeric(fn, cos, labels), atol=1e-6)
    norms = RNG.uniform(5, 40, len(labels))
    ada = AdaFaceLoss(scale=16.0, margin=0.4, h=1.0)
    ada.batch_mean, ada.batch_std = 20.0, 5.0  # z spread over [-1, 1], some at the ends
    cos[3, labels[3]] = 0.999999  # theta near 0: with z = 1 its angle is clipped at eps
    norms[3] = 40.0
    fn = lambda c, y: ada(c, asarray(norms), y, update=False)
    _, got = run(fn, cos, labels)
    np.testing.assert_allclose(got, numeric(fn, cos, labels), atol=1e-6)
    assert got[3, labels[3]] == 0.0  # clipped: no gradient through the target


def check_cosine_linear() -> None:
    """Cosines of the normalised rows and columns, norms kept; backward against central differences (float64)."""
    x = RNG.standard_normal((5, 8)) * 3
    layer = CosineLinear(8, 4)
    w = to_numpy(layer.weight.value).astype(np.float64)
    got = to_numpy(layer.forward(asarray(x))).astype(np.float64)
    norms = np.sqrt((x * x).sum(axis=1, keepdims=True) + 1e-6)  # eps inside, as L2Norm
    u, v = x / norms, w / np.sqrt((w * w).sum(axis=0, keepdims=True) + 1e-6)
    # MLX's float32 matmuls sit ~1e-3 from float64
    np.testing.assert_allclose(got, u @ v, atol=TOL if BACKEND != "mlx" else 2e-3)
    np.testing.assert_allclose(to_numpy(layer.norms), norms[:, 0], rtol=1e-6)
    if not F64:
        return
    weights = RNG.standard_normal((5, 4))
    layer.zero_grad()
    layer.forward(asarray(x))
    dx = to_numpy(layer.backward(asarray(weights)))
    dw = to_numpy(layer.weight.grad)

    def loss(xv, wv):
        lay = CosineLinear(8, 4)
        lay.weight = Param(asarray(wv))
        return float((to_numpy(lay.forward(asarray(xv))) * weights).sum())

    h = 1e-6
    for arr, grad, which in ((x, dx, 0), (w, dw, 1)):
        num = np.zeros_like(arr)
        for i in np.ndindex(arr.shape):
            up, down = arr.copy(), arr.copy()
            up[i] += h
            down[i] -= h
            args_up = (up, w) if which == 0 else (x, up)
            args_down = (down, w) if which == 0 else (x, down)
            num[i] = (loss(*args_up) - loss(*args_down)) / (2 * h)
        np.testing.assert_allclose(grad, num, atol=1e-7)
    try:
        CosineLinear(8, 4).backward(asarray(weights))
    except RuntimeError:
        return
    raise AssertionError("backward before forward accepted")


def main() -> int:
    ok = True
    for check in (check_arcface, check_adaface, check_running_stats, check_gradients,
                  check_cosine_linear):  # fmt: skip
        try:
            check()
            print(f"{check.__name__}: ok")
        except Exception as e:  # noqa: BLE001 - report every failing check
            ok = False
            print(f"{check.__name__}: FAIL {type(e).__name__}: {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
