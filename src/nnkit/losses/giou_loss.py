"""Generalized IoU loss for boxes (cx, cy, w, h), and its gradient."""

from ..base.backend import DTYPE, Array, xp


def giou_loss(pred: Array, target: Array, eps: float = 1e-7) -> tuple[Array, Array]:
    """``sum(1 - GIoU)`` over pairs of boxes, and its gradient w.r.t. ``pred`` (Rezatofighi et al., 2019).

    Boxes are (cx, cy, w, h), so pred, target (N, 4) -> (0-d loss, d_pred).
    GIoU = IoU - (C - U) / C, with U the union and C the smallest box
    enclosing both, so the loss is 2 - IoU - U / C: it still pulls boxes that
    don't overlap. Where a min or max ties, the gradient goes to ``pred``'s side.
    """

    def corners(box: Array) -> tuple[Array, Array, Array, Array]:
        cx, cy, bw, bh = box[:, 0], box[:, 1], box[:, 2], box[:, 3]
        return cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2

    ax0, ay0, ax1, ay1 = corners(pred)
    bx0, by0, bx1, by1 = corners(target)
    iw_raw = xp.minimum(ax1, bx1) - xp.maximum(ax0, bx0)
    ih_raw = xp.minimum(ay1, by1) - xp.maximum(ay0, by0)
    iw, ih = xp.maximum(iw_raw, 0.0), xp.maximum(ih_raw, 0.0)
    inter = iw * ih
    aw, ah = ax1 - ax0, ay1 - ay0
    union = aw * ah + (bx1 - bx0) * (by1 - by0) - inter + eps
    cw = xp.maximum(ax1, bx1) - xp.minimum(ax0, bx0)
    ch = xp.maximum(ay1, by1) - xp.minimum(ay0, by0)
    enclose = cw * ch + eps
    loss = (2.0 - inter / union - union / enclose).sum()

    d_inter = -1.0 / union - inter / union**2 + 1.0 / enclose
    d_area = inter / union**2 - 1.0 / enclose  # pred's area, through the union
    d_enclose = union / enclose**2

    def on(cond: Array) -> Array:
        return xp.where(cond, 1.0, 0.0)

    g_iw = d_inter * ih * on(iw_raw > 0)
    g_ih = d_inter * iw * on(ih_raw > 0)
    d_ax1 = g_iw * on(ax1 <= bx1) + d_area * ah + d_enclose * ch * on(ax1 >= bx1)
    d_ax0 = -g_iw * on(ax0 >= bx0) - d_area * ah - d_enclose * ch * on(ax0 <= bx0)
    d_ay1 = g_ih * on(ay1 <= by1) + d_area * aw + d_enclose * cw * on(ay1 >= by1)
    d_ay0 = -g_ih * on(ay0 >= by0) - d_area * aw - d_enclose * cw * on(ay0 <= by0)
    d_pred = xp.stack(
        [d_ax0 + d_ax1, d_ay0 + d_ay1, (d_ax1 - d_ax0) / 2, (d_ay1 - d_ay0) / 2], axis=1
    )
    return loss, d_pred.astype(DTYPE)
