"""Phần tính toán so sánh (chỉ cần numpy): chạy các mô hình trên danh sách ảnh, dựng bảng chỉ số cùng thước đo.

Công bằng: mọi mô hình nhận CÙNG khung hình gốc 1280x720, đo trên CÙNG tập ảnh test, cùng thước đo (sai số / kích thước tay).
Khung không tìm thấy tay được tính là SAI (điểm bị đặt rất xa nhãn) trong PCK / lệch xa / nhầm ngón;
sai số px (mean/median/p90) chỉ tính trên các khung mô hình tìm thấy tay, kèm tỉ lệ tìm thấy để đọc cho đúng.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np

from baselines import gt_box
from data_pipeline import K, KEYPOINT_NAMES
from metrics import Preds, accept_mask, summarize


def run_method(pred, recs, read_bgr: Callable, use_box: bool = False, every: int = 100) -> dict:
    N = len(recs)
    P, C, F = np.zeros((N, K, 2), np.float32), np.zeros((N, K), np.float32), np.zeros(N, bool)
    for n, r in enumerate(recs):
        frame = read_bgr(r)
        box = gt_box(r.kp, r.width, r.height) if (use_box and getattr(pred, "uses_box", False)) else None
        P[n], C[n], F[n] = pred.predict(frame, box)
        if (n + 1) % every == 0:
            print(f"  {pred.name}: {n + 1}/{N}", flush=True)
    return dict(P=P, C=C, found=F)


def make_preds(recs, out: dict, fair: bool = True) -> Preds:
    G = np.stack([r.kp for r in recs]).astype(np.float32)
    V = np.stack([r.inside for r in recs]).copy()
    S = np.array([r.size for r in recs], np.float32)
    P = out["P"].copy()
    bad = ~out["found"]
    P[bad] = G[bad] + S[bad, None, None] * np.array([10.0, 0.0], np.float32)   # không tìm thấy = sai hẳn
    if fair:
        V[:, 5] = False                       # bỏ điểm palm (định nghĩa khác nhau giữa các mô hình)
    return Preds(P, G, V, S, out["C"], list(recs))


def per_image_px(pr: Preds, found: np.ndarray) -> np.ndarray:
    e = np.where(pr.V.any(1), (pr.err * pr.V).sum(1) / pr.V.sum(1).clip(1), np.nan)
    return np.where(found, e, np.nan)


def stats(pr: Preds, found: np.ndarray, cfg) -> dict:
    acc = accept_mask(pr, cfg)
    s = summarize(pr, cfg, True)
    d = pr.subset(acc & found)
    e = d.err[d.V]
    s.update(det=float(found[acc].mean()) if acc.any() else float("nan"),
             px_det=float(e.mean()) if len(e) else float("nan"),
             med_det=float(np.median(e)) if len(e) else float("nan"),
             p90_det=float(np.percentile(e, 90)) if len(e) else float("nan"))
    return s


def table_main(names: List[str], prs: Dict[str, Preds], founds: Dict[str, np.ndarray], cfg,
               ms: Dict[str, float]) -> str:
    rows = {n: stats(prs[n], founds[n], cfg) for n in names}
    w = max(len(n) for n in names) + 2
    head = (f"{'Mo hinh':{w}s}| tim thay tay | sai so TB* | median* |  p90*  | PCK@10% | PCK@5% | anh lech xa | anh nham ngon | ms/khung | FPS")
    L = [head, "-" * len(head)]
    for n in names:
        s = rows[n]
        L.append(f"{n:{w}s}|   {s['det'] * 100:5.1f}%    | {s['px_det']:7.1f}px | {s['med_det']:5.1f}px | {s['p90_det']:5.1f}px |"
                 f"  {s['pck10']:.3f}  | {s['pck05']:.3f}  |   {s['gross_img'] * 100:5.1f}%    |    {s['swap_img'] * 100:5.1f}%     |"
                 f" {ms[n]:7.1f}  | {1000 / ms[n]:5.0f}")
    L.append("(*) chỉ tính trên khung mô hình tìm thấy tay. PCK / lệch xa / nhầm ngón tính trên TẤT CẢ ảnh, khung không tìm thấy = sai.")
    return "\n".join(L)


def table_by_vis(names, prs, founds, cfg) -> str:
    L = ["Trang thai tay | " + " | ".join(f"{n[:22]:22s}" for n in names), "-" * (17 + 25 * len(names))]
    for v in ("visible", "occluded"):
        cells = []
        for n in names:
            pr = prs[n]
            m = np.array([r.vis == v for r in pr.recs]) & accept_mask(pr, cfg)
            if m.sum() == 0:
                cells.append(f"{'(khong co mau)':22s}")
                continue
            s = summarize(pr.subset(m), cfg, False)
            cells.append(f"PCK10 {s['pck10']:.2f} lech {s['gross_img'] * 100:4.1f}% n={int(m.sum()):3d}")
        L.append(f"{v:14s} | " + " | ".join(cells))
    return "\n".join(L)


def table_by_point(names, prs_all, founds, cfg) -> str:
    L = ["Sai so TB tung diem (px, chi khung tim thay; palm: dinh nghia co the khac nhau)",
         f"{'':8s}" + "".join(f"{n[:22]:>24s}" for n in names)]
    for k in range(K):
        row = f"{KEYPOINT_NAMES[k]:8s}"
        for n in names:
            pr = prs_all[n]
            m = accept_mask(pr, cfg) & founds[n] & pr.V[:, k]
            row += f"{pr.err[m, k].mean() if m.any() else float('nan'):24.1f}"
        L.append(row)
    return "\n".join(L)