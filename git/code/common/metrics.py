"""Giải mã heatmap và các chỉ số đánh giá. Phần lớn chỉ cần numpy; PyTorch chỉ nạp khi gọi collect_predictions.

Chỉ số (đều tính trên ảnh gốc 1280x720; "kích thước tay" = cạnh lớn của bbox bàn tay):
  px / median / p90 : sai số tính bằng pixel
  PCK@5%, PCK@10%   : tỉ lệ điểm có sai số nhỏ hơn 5% / 10% kích thước tay
  lệch xa           : điểm sai > gross_frac (25%) kích thước tay;  *_img = tỉ lệ ẢNH có ít nhất một điểm như vậy
  nhầm ngón         : đầu ngón sai > swap_own_frac (15%) kích thước tay VÀ gần nhãn của một ngón khác hơn rõ rệt
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from data_pipeline import K, KEYPOINT_NAMES, Record


# ----------------------------------------------------------------------------- giải mã
def decode_heatmaps(hm: np.ndarray, stride: int):
    """hm (B,K,H,W) -> (pts (B,K,2) tính theo px ảnh đầu vào mạng, conf (B,K)).
    Vị trí = trọng tâm các pixel gần đỉnh (cho độ chính xác dưới 1 ô heatmap); conf = giá trị đỉnh."""
    B, Kk, H, W = hm.shape
    pts = np.zeros((B, Kk, 2), np.float32)
    conf = np.zeros((B, Kk), np.float32)
    for b in range(B):
        for k in range(Kk):
            m = hm[b, k]
            y, x = divmod(int(m.argmax()), W)
            peak = float(m[y, x])
            conf[b, k] = peak
            y0, y1, x0, x1 = max(y - 2, 0), min(y + 3, H), max(x - 2, 0), min(x + 3, W)
            p = np.clip(m[y0:y1, x0:x1] - 0.5 * peak, 0, None)
            sp = float(p.sum())
            if sp > 1e-6:
                gy, gx = np.mgrid[y0:y1, x0:x1]
                pts[b, k] = ((p * gx).sum() / sp, (p * gy).sum() / sp)
            else:
                pts[b, k] = (x, y)
    return pts * stride, conf


# ----------------------------------------------------------------------------- kết quả dự đoán
@dataclass
class Preds:
    P: np.ndarray            # (N,K,2) dự đoán, px ảnh gốc
    G: np.ndarray            # (N,K,2) nhãn, px ảnh gốc
    V: np.ndarray            # (N,K) bool, điểm hợp lệ (nhãn nằm trong khung)
    S: np.ndarray            # (N,) kích thước tay
    C: np.ndarray            # (N,K) độ tin cậy
    recs: List[Record]
    loss: float = 0.0

    @property
    def err(self) -> np.ndarray:
        return np.linalg.norm(self.P - self.G, axis=-1)

    @property
    def rel(self) -> np.ndarray:
        return self.err / self.S[:, None]

    def subset(self, mask: np.ndarray) -> "Preds":
        m = np.asarray(mask, bool)
        return Preds(self.P[m], self.G[m], self.V[m], self.S[m], self.C[m],
                     [r for r, k in zip(self.recs, m) if k], self.loss)


def collect_predictions(model, loader, device, cfg, with_loss: bool = True) -> Preds:
    """Chạy mô hình trên một DataLoader (không xáo trộn) và gom kết quả."""
    import torch
    from losses import heatmap_loss
    model.eval()
    P, G, V, S, C, I = [], [], [], [], [], []
    ls = ln = 0.0
    use_amp = bool(cfg.amp and device.type == "cuda")
    with torch.no_grad():
        for x, hm, valid, kp, size, scale, idx in loader:
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(x.to(device, non_blocking=True))
            if with_loss:
                l = heatmap_loss(out, hm.to(device), valid.to(device), cfg.fg_weight, 0)
                nv = float(valid.sum())
                ls += l.item() * nv
                ln += nv
            pts, conf = decode_heatmaps(out.float().cpu().numpy(), cfg.stride)
            P.append(pts / scale.numpy().reshape(-1, 1, 1))
            G.append(kp.numpy()); V.append(valid.numpy() > 0.5); S.append(size.numpy())
            C.append(conf); I.append(idx.numpy())
    order = np.concatenate(I)
    ds = loader.dataset
    return Preds(np.concatenate(P), np.concatenate(G), np.concatenate(V), np.concatenate(S),
                 np.concatenate(C), [ds.recs[i] for i in order], ls / max(ln, 1.0))


# ----------------------------------------------------------------------------- chỉ số
def accept_mask(pr: Preds, cfg) -> np.ndarray:
    """Ảnh được tính vào chỉ số "đạt": không thuộc nhóm bị loại (mặc định invisible = tay bị cắt) và có điểm hợp lệ."""
    return np.array([(r.vis not in cfg.exclude_vis) and bool(pr.V[n].any()) for n, r in enumerate(pr.recs)], bool)


def swap_matrix(pr: Preds, own_frac: float, margin: float):
    """Trả về (swapped (N,5) bool, evaluated (N,5) bool) cho 5 đầu ngón."""
    N = len(pr.P)
    sw = np.zeros((N, 5), bool)
    ev = np.zeros((N, 5), bool)
    for n in range(N):
        for i in range(5):
            if not pr.V[n, i]:
                continue
            ev[n, i] = True
            own = float(np.linalg.norm(pr.P[n, i] - pr.G[n, i]))
            if own <= own_frac * pr.S[n]:
                continue
            others = [float(np.linalg.norm(pr.P[n, i] - pr.G[n, j])) for j in range(5) if j != i and pr.V[n, j]]
            if others and min(others) < margin * own:
                sw[n, i] = True
    return sw, ev


def summarize(pr: Preds, cfg, only_accept: bool = True) -> dict:
    if only_accept:
        pr = pr.subset(accept_mask(pr, cfg))
    v = pr.V
    if len(pr.P) == 0 or v.sum() == 0:
        return dict(n_img=0, n_pts=0, loss=pr.loss, px=float("nan"), median=float("nan"), p90=float("nan"),
                    pck05=float("nan"), pck10=float("nan"), gross_pt=float("nan"), gross_img=float("nan"),
                    swap_pt=float("nan"), swap_img=float("nan"))
    e, r = pr.err[v], pr.rel[v]
    sw, ev = swap_matrix(pr, cfg.swap_own_frac, cfg.swap_margin)
    return dict(n_img=len(pr.P), n_pts=int(v.sum()), loss=pr.loss, px=float(e.mean()), median=float(np.median(e)),
                p90=float(np.percentile(e, 90)), pck05=float((r < 0.05).mean()), pck10=float((r < 0.10).mean()),
                gross_pt=float((r > cfg.gross_frac).mean()),
                gross_img=float((((pr.rel > cfg.gross_frac) & v).any(1)).mean()),
                swap_pt=float(sw.sum() / max(ev.sum(), 1)), swap_img=float(sw.any(1).mean()))


def acceptance(s: dict, fps: Optional[float], cfg) -> list:
    """Danh sách (tên chỉ số, giá trị, ngưỡng, đạt?). Ngưỡng nằm trong config.py và là ngưỡng tạm."""
    rows = [("PCK@10%", f"{s['pck10']:.3f}", f">= {cfg.accept_pck10}", s["pck10"] >= cfg.accept_pck10),
            ("ảnh có điểm lệch xa", f"{s['gross_img'] * 100:.1f}%", f"<= {cfg.accept_gross_img * 100:.0f}%",
             s["gross_img"] <= cfg.accept_gross_img),
            ("ảnh có ngón bị nhầm", f"{s['swap_img'] * 100:.1f}%", f"<= {cfg.accept_swap_img * 100:.0f}%",
             s["swap_img"] <= cfg.accept_swap_img)]
    if fps is not None:
        rows.append(("FPS", f"{fps:.0f}", f">= {cfg.accept_fps:.0f}", fps >= cfg.accept_fps))
    return rows


def _line(err, rel, mask) -> str:
    e, r = err[mask], rel[mask]
    if len(e) == 0:
        return "   (không có mẫu)"
    return (f"n={len(e):5d}  mean={e.mean():6.1f}px  median={np.median(e):6.1f}px  p90={np.percentile(e, 90):6.1f}px  "
            f"PCK@5%={np.mean(r < .05):.3f}  PCK@10%={np.mean(r < .10):.3f}")


def format_summary(s: dict) -> str:
    return (f"{s['n_img']} ảnh, {s['n_pts']} điểm | sai số TB {s['px']:.1f}px  median {s['median']:.1f}px  "
            f"p90 {s['p90']:.1f}px | PCK@5% {s['pck05']:.3f}  PCK@10% {s['pck10']:.3f} | "
            f"lệch xa: {s['gross_pt'] * 100:.1f}% điểm, {s['gross_img'] * 100:.1f}% ảnh | "
            f"nhầm ngón: {s['swap_pt'] * 100:.1f}% đầu ngón, {s['swap_img'] * 100:.1f}% ảnh")


def format_report(pr: Preds, cfg, title: str = "", fps: Optional[float] = None) -> str:
    out = [f"===== {title} ====="]
    out.append("[Tính vào chỉ số đạt] (bỏ nhóm " + ", ".join(cfg.exclude_vis) + "): " +
               format_summary(summarize(pr, cfg, True)))
    out.append("[Tất cả ảnh]                       : " + format_summary(summarize(pr, cfg, False)))
    err, rel, V = pr.err, pr.rel, pr.V
    flat = np.sort(err[V])[::-1]
    if len(flat):
        out.append(f"10% điểm sai nhất chiếm {flat[:max(1, len(flat) // 10)].sum() / flat.sum() * 100:.0f}% tổng sai số")
    out += ["", "-- Theo từng điểm (tất cả ảnh) --"]
    for k in range(K):
        m = np.zeros_like(V)
        m[:, k] = V[:, k]
        out.append(f"{KEYPOINT_NAMES[k]:7s}: " + _line(err, rel, m))
    out += ["", "-- Theo trạng thái bàn tay (CVAT) --"]
    vis = np.array([r.vis for r in pr.recs])
    for v in sorted(set(vis)):
        out.append(f"{v:9s}: " + _line(err, rel, V & (vis == v)[:, None]))
    out += ["", "-- Theo camera --"]
    cam = np.array([r.cam for r in pr.recs])
    for c in sorted(set(cam)):
        out.append(f"{c:9s}: " + _line(err, rel, V & (cam == c)[:, None]))
    out += ["", "-- Đạt / chưa đạt (ngưỡng tạm trong config.py) --"]
    for name, val, thr, ok in acceptance(summarize(pr, cfg, True), fps, cfg):
        out.append(f"{'ĐẠT ' if ok else 'CHƯA'}  {name:22s} {val:>8s}   (yêu cầu {thr})")
    return "\n".join(out)