"""Check the detection pieces: DeformableAttention and the detection losses.

python -m tests.detection_check                                          # MLX autodiff
NNKIT_BACKEND=numpy NNKIT_DTYPE=float64 python -m tests.detection_check  # finite differences

DeformableAttention's sampling is checked against its definition first (a
point at a cell's centre reads that cell, half-way between two cells their
mean, off the map zero, on the map's edge half the edge cell), then every
gradient (parameters, queries, references, values) with centre and box
references, some samples falling off the map. The losses' gradients follow,
with soft targets, weights and per-class masks, and overlapping, nested and
disjoint boxes; GIoU's values are checked at its limits. On MLX the layer
must also give the same results through compile_fn. Exits non-zero if any
check fails.
"""

import numpy as np

from nnkit.base import (
    BACKEND,
    DTYPE,
    Param,
    asarray,
    compile_fn,
    normal,
    seed,
    to_numpy,
    uniform,
    xp,
)
from nnkit.layers import DeformableAttention
from nnkit.losses import box_l1_loss, giou_loss, sigmoid_bce, sigmoid_focal_loss
from tests.gradcheck import reference_grads, relative_error


def sampler() -> DeformableAttention:
    """One head, one point, identity projections, no offsets: output = the map at the reference."""
    attn = DeformableAttention(4, n_heads=1, n_points=1)
    for lin in (attn.value_proj, attn.out_proj):
        lin.weight.value = asarray(np.eye(4), DTYPE)
    attn.offsets.bias.value = xp.zeros_like(attn.offsets.bias.value)  # pyright: ignore[reportOptionalMemberAccess]
    return attn


def check_sampling() -> float:
    h, w = 2, 3
    cells = np.arange(h * w * 4, dtype=np.float64).reshape(1, h * w, 4) + 1.0
    value = asarray(cells, DTYPE)
    grid = cells.reshape(h, w, 4)
    points = {  # (x, y) in [0, 1] of the map -> the expected reading
        "centre of cell (1, 0)": ((1.5 / w, 0.5 / h), grid[0, 1]),
        "centre of cell (2, 1)": ((2.5 / w, 1.5 / h), grid[1, 2]),
        "between (0, 0) and (1, 0)": (
            (1.0 / w, 0.5 / h),
            (grid[0, 0] + grid[0, 1]) / 2,
        ),
        "left edge of row 1": ((0.0, 1.5 / h), grid[1, 0] / 2),
        "off the map": ((-0.5, 0.5), np.zeros(4)),
    }
    attn = sampler()
    ref = asarray(np.array([[p for p, _ in points.values()]]), DTYPE)
    out = to_numpy(attn.forward(normal(1.0, (1, len(points), 4)), ref, value, (h, w)))[
        0
    ]
    want = np.stack([v for _, v in points.values()])
    return float(np.abs(out - want).max() / np.abs(want).max())


def check_attention(ref_dim: int) -> float:
    """Every gradient, with centre (2) or box (4) references; some samples land off the map."""
    seed(1)
    b, q, d, h, w = 2, 3, 8, 3, 4
    attn = DeformableAttention(d, n_heads=2, n_points=3)
    for p in attn.parameters():
        p.value = p.value + normal(0.3, p.shape)  # away from the special start
    query = Param(normal(1.0, (b, q, d)))
    value = Param(normal(1.0, (b, h * w, d)))
    if ref_dim == 2:
        ref = Param(uniform(0.15, 0.85, (b, q, 2)))
    else:
        ref = Param(
            xp.concatenate(
                [uniform(0.3, 0.7, (b, q, 2)), uniform(0.2, 0.6, (b, q, 2))], -1
            )
        )
    weights = normal(1.0, (b, q, d))
    params = [query, ref, value, *attn.parameters()]

    def loss():
        return (
            attn.forward(query.value, ref.value, value.value, (h, w)) * weights
        ).sum()

    attn.zero_grad()
    loss()
    query.grad, ref.grad, value.grad = attn.backward(weights)
    return relative_error(params, reference_grads(params, loss))


def check_classification() -> dict[str, float]:
    seed(2)
    n, c = 6, 5
    rng = np.random.default_rng(0)
    logits = Param(normal(2.0, (n, c)))
    targets = asarray(
        rng.random((n, c)) * (rng.random((n, c)) < 0.5), DTYPE
    )  # soft, half 0
    weights = asarray(rng.random((n, c)) + 0.5, DTYPE)
    mask = asarray(rng.random((n, c)) < 0.7)
    losses = {
        "sigmoid_bce, weighted, masked": lambda x: sigmoid_bce(
            x, targets, weights, mask
        ),
        "sigmoid_focal_loss, masked": lambda x: sigmoid_focal_loss(
            x, targets, mask=mask
        ),
        "sigmoid_focal_loss, no alpha, gamma 1.5": lambda x: sigmoid_focal_loss(
            x, targets, alpha=-1.0, gamma=1.5
        ),
    }
    errors = {}
    for name, fn in losses.items():
        logits.grad = fn(logits.value)[1]
        errors[name] = relative_error(
            [logits], reference_grads([logits], lambda fn=fn: fn(logits.value)[0])
        )
    # a masked-out entry contributes nothing, whatever its logit
    loss, grad = sigmoid_bce(
        logits.value, targets, mask=xp.zeros((n, c), dtype=xp.bool_)
    )
    assert float(to_numpy(loss)) == 0.0 and not np.abs(to_numpy(grad)).any()
    return errors


def check_boxes() -> dict[str, float]:
    # overlapping, pred inside target, disjoint; no coordinates tie
    pred = Param(
        asarray(
            [[0.5, 0.5, 0.4, 0.3], [0.3, 0.6, 0.2, 0.2], [0.7, 0.2, 0.1, 0.15]], DTYPE
        )
    )
    target = asarray(
        [[0.55, 0.45, 0.35, 0.42], [0.32, 0.61, 0.5, 0.45], [0.2, 0.8, 0.1, 0.1]], DTYPE
    )
    errors = {}
    for name, fn in (("giou_loss", giou_loss), ("box_l1_loss", box_l1_loss)):
        pred.grad = fn(pred.value, target)[1]
        errors[name] = relative_error(
            [pred], reference_grads([pred], lambda fn=fn: fn(pred.value, target)[0])
        )
    same = float(to_numpy(giou_loss(target, target)[0]))
    far = (
        asarray([[0.0, 0.0, 0.01, 0.01]], DTYPE),
        asarray([[1.0, 1.0, 0.01, 0.01]], DTYPE),
    )
    apart = float(to_numpy(giou_loss(*far)[0]))
    assert same < 1e-4, f"a box against itself: loss {same}, want 0 (float32 rounding)"
    assert 1.95 < apart <= 2.0, f"tiny boxes far apart: loss {apart}, want ~2"
    return errors


def check_compiled() -> float:
    """Forward and backward through compile_fn match the plain run (MLX only)."""
    if BACKEND != "mlx":
        return 0.0
    seed(3)
    attn = DeformableAttention(8, n_heads=2, n_points=2)
    query, value, dy = (
        normal(1.0, (2, 3, 8)),
        normal(1.0, (2, 12, 8)),
        normal(1.0, (2, 3, 8)),
    )
    boxes = uniform(0.2, 0.8, (2, 3, 4))

    def step(query, boxes, value, dy):
        out = attn.forward(query, boxes, value, (3, 4))
        return [out, *attn.backward(dy)]

    runs = []
    for fn in (step, compile_fn(step, attn)):
        attn.zero_grad()
        outs = fn(query, boxes, value, dy)
        runs.append(
            [to_numpy(a) for a in outs] + [to_numpy(p.grad) for p in attn.parameters()]
        )
    return max(float(np.abs(a - b).max()) for a, b in zip(*runs, strict=True))


def main() -> int:
    tol = 1e-4 if BACKEND == "mlx" else 1e-7
    ok = True

    def report(label: str, err: float, limit: float = tol) -> None:
        nonlocal ok
        ok &= err < limit
        status = "ok" if err < limit else "FAIL"
        print(
            f"[nnkit/{BACKEND}] {label}: max err {err:.2e} (tol {limit:.0e})  {status}"
        )

    report("deformable sampling vs its definition", check_sampling(), 1e-6)
    report("deformable attention, centre references", check_attention(2))
    report("deformable attention, box references", check_attention(4))
    for name, err in (check_classification() | check_boxes()).items():
        report(name, err)
    report("deformable attention, compiled == plain", check_compiled(), 1e-5)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
