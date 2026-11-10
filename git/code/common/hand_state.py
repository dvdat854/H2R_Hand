"""Từ toạ độ 3D (cm) của 7 điểm -> (1) trạng thái gập/duỗi 5 ngón (công thức 7-9), (2) góc cổ tay (công thức 10-14).

Thứ tự điểm = POINT_NAMES: 0 thumb, 1 index, 2 middle, 3 ring, 4 pinky, 5 palm, 6 wrist.
Hệ trục: x sang TRÁI, y về TRƯỚC (dọc cẳng tay), z lên TRÊN.

Ngón:   d_i = |tip_i - palm|;  gập (1) nếu d_i < T_i, duỗi (0) nếu d_i >= T_i.  Vector s = [s_thumb..s_pinky].
        Có trễ (hysteresis): chỉ đổi trạng thái khi d vượt T_i một khoảng `margin` -> không nhấp nháy quanh ngưỡng.
Cổ tay: v = palm - wrist
        yaw   (lệch trái/phải, quanh z)  = atan2(v_x, v_y)                    >0: bàn tay lệch sang TRÁI
        pitch (gập/ngửa cổ tay, quanh x) = atan2(v_z, hypot(v_x, v_y))        >0: bàn tay ngẩng LÊN
        Quay ngược yaw, pitch cho thumb, pinky quanh wrist -> bàn tay "không gập cổ tay" (v trùng +y);
        a = thumb' - palm', b = pinky' - palm', n = a x b;  roll = atan2(n_x, n_z)
        roll = 0: lòng bàn tay ÚP (n hướng +z); |roll| = 90: bàn tay dựng nghiêng; ±180: NGỬA.
        Dấu của roll (nghiêng sang trái hay phải) NÊN kiểm tra bằng cách xoay tay thật (hệ x-trái,y-trước,z-lên là hệ tay trái).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
PALM, WRIST = 5, 6


# ----------------------------------------------------------------------------------------------- ngón
def finger_dists(xyz: np.ndarray) -> np.ndarray:
    """xyz (7,3) hoặc (N,7,3) -> (5,) hoặc (N,5): khoảng cách đầu ngón -> tâm lòng bàn tay (công thức 7)."""
    xyz = np.asarray(xyz, float)
    return np.linalg.norm(xyz[..., :5, :] - xyz[..., PALM:PALM + 1, :], axis=-1)


def thumb_tip_dist(xyz: np.ndarray) -> np.ndarray:
    """Khoảng cách từ đầu ngón cái tới đầu ngón gần nhất trong (trỏ, giữa, nhẫn). xyz (7,3) hoặc (N,7,3).
    Khi ngón cái gập, đầu nó chạm/gần các đầu ngón khác (1-4 cm); khi duỗi hoặc dựng lên thì xa (>= 8 cm).
    Tốt hơn khoảng cách tới lòng bàn tay (chênh gập/duỗi chỉ 7 so với 8 cm khi ngón cái dựng lên)."""
    xyz = np.asarray(xyz, float)
    d = np.linalg.norm(xyz[..., 1:4, :] - xyz[..., 0:1, :], axis=-1)
    return d.min(axis=-1)


def otsu_threshold(d: np.ndarray):
    """Ngưỡng tách 2 cụm cho dãy 1 chiều. Trả (ngưỡng, tâm cụm gập, tâm cụm duỗi, độ tách = chênh tâm / độ lệch chuẩn gộp)."""
    d = np.sort(np.asarray(d, float)[np.isfinite(d)])
    if len(d) < 10:
        return None
    best, bt = -1.0, None
    for i in range(3, len(d) - 3):
        w0, w1 = i / len(d), 1 - i / len(d)
        v = w0 * w1 * (d[:i].mean() - d[i:].mean()) ** 2
        if v > best:
            best, bt = v, i
    lo, hi = d[:bt], d[bt:]
    thr = 0.5 * (lo.max() + hi.min())
    pooled = np.sqrt((lo.var() * len(lo) + hi.var() * len(hi)) / len(d)) + 1e-9
    return float(thr), float(lo.mean()), float(hi.mean()), float((hi.mean() - lo.mean()) / pooled)


def fit_thresholds(D: np.ndarray, valid: np.ndarray | None = None, margin_frac: float = 0.05, tip: np.ndarray | None = None,
                   tip_valid: np.ndarray | None = None):
    """D (N,5) khoảng cách; valid (N,5) bool. Trả dict {thr: {ngón: cm}, margin: {ngón: cm}, info: {...}}."""
    out = {"thr": {}, "margin": {}, "info": {}}
    for i, n in enumerate(FINGERS):
        d = D[:, i] if valid is None else D[valid[:, i], i]
        r = otsu_threshold(d)
        if r is None:
            continue
        thr, m_lo, m_hi, sep = r
        out["thr"][n] = round(thr, 2)
        out["margin"][n] = round(margin_frac * (m_hi - m_lo), 2)
        out["info"][n] = {"gap_mean": round(m_lo, 2), "duoi_mean": round(m_hi, 2), "do_tach": round(sep, 2), "n": int(len(d))}
    if tip is not None:
        d = tip if tip_valid is None else tip[tip_valid]
        r = otsu_threshold(d)
        if r is not None:
            thr, m_lo, m_hi, sep = r
            out["thumb_tip"] = {"thr": round(thr, 2), "margin": round(max(margin_frac * (m_hi - m_lo), 0.3), 2),
                                "gap_mean": round(m_lo, 2), "duoi_mean": round(m_hi, 2), "do_tach": round(sep, 2), "n": int(len(d))}
    return out


def save_thresholds(path, th: dict) -> None:
    Path(path).write_text(json.dumps(th, indent=2, ensure_ascii=False), encoding="utf-8")


def load_thresholds(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class FingerState:
    """Bộ phân loại gập/duỗi có trễ. update(xyz, ok) -> vector nhị phân (5,) int (1 = gập).
    - Ngón cái: nếu file ngưỡng có khoá "thumb_tip" thì dùng khoảng cách đầu ngón cái -> đầu ngón gần nhất (xem thumb_tip_dist),
      ngược lại dùng khoảng cách tới lòng bàn tay như 4 ngón còn lại.
    - Điểm KHÔNG hợp lệ (hai camera lệch y > ngưỡng): không giữ trạng thái mãi mãi; chỉ đổi khi khoảng cách vượt ngưỡng
      thêm `untrusted_extra` cm (tức là rõ ràng), vì khoảng cách lúc này có thể sai vài cm."""

    def __init__(self, th: dict, untrusted_extra: float = 2.0):
        self.thr = np.array([th["thr"][n] for n in FINGERS], float)
        self.mar = np.array([th.get("margin", {}).get(n, 0.0) for n in FINGERS], float)
        self.tip = th.get("thumb_tip")
        self.extra = untrusted_extra
        self.state = None

    def _dists(self, xyz):
        d = finger_dists(xyz)
        thr, mar = self.thr.copy(), self.mar.copy()
        if self.tip:
            d[0] = float(thumb_tip_dist(xyz)); thr[0] = self.tip["thr"]; mar[0] = self.tip.get("margin", 0.3)
        return d, thr, mar

    def update(self, xyz, ok=None):
        d, thr, mar = self._dists(xyz)
        okv = np.ones(7, bool) if ok is None else np.asarray(ok, bool)
        trusted = okv[:5] & bool(okv[PALM])
        if self.tip:
            trusted[0] = bool(okv[0] and okv[1:4].all() and okv[PALM])
        m = np.where(trusted, mar, mar + self.extra)                   # điểm kém tin cậy: cần vượt ngưỡng xa hơn mới đổi
        if self.state is None:
            self.state = (d < thr).astype(int)
        flex = d < thr - m
        ext = d > thr + m
        self.state = np.where(flex, 1, np.where(ext, 0, self.state))   # vùng giữa: giữ trạng thái cũ
        return self.state.copy()


# ----------------------------------------------------------------------------------------------- cổ tay
def _rx(t):   # quay quanh x
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rz(t):   # quay quanh z
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _ry(t):   # quay quanh y
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def wrist_angles(xyz: np.ndarray) -> dict:
    """xyz (7,3) cm -> dict(yaw, pitch, roll [độ], normal, quality). Công thức 10-14.

    Thứ tự phân rã: GẬP/NGỬA (pitch, quanh x) lấy trước, LỆCH TRÁI/PHẢI (yaw) lấy sau:
        v = Rx(pitch) . (v_x, h, 0)      h = hypot(v_y, v_z)      pitch = atan2(v_z, v_y)      yaw = atan2(v_x, h)
    Kì dị chỉ xảy ra khi yaw = +-90 (cổ tay không thể), khác với thứ tự yaw-trước-pitch-sau bị kì dị khi bàn tay dựng đứng
    (pitch ~ 90) - lúc đó yaw = atan2(v_x, v_y) trở nên bất định và kéo roll lệch theo.
    quality = sin(góc giữa a và b) = độ tin cậy của roll (thumb và pinky trùng nhau/quá gần -> ~0).
    """
    p = np.asarray(xyz, float)
    w, c = p[WRIST], p[PALM]
    v = c - w                                                         # (10) vector định hướng cổ tay
    pitch = np.arctan2(v[2], v[1])                                    # (11) gập/ngửa, quanh x
    h = np.hypot(v[1], v[2])
    yaw = np.arctan2(v[0], h)                                         #      lệch trái/phải, quanh z
    R = _rz(yaw) @ _rx(-pitch)                                        # khử pitch rồi khử yaw -> v' = (0, |v|, 0)
    th = R @ (p[0] - w) + w
    pk = R @ (p[4] - w) + w
    ce = R @ (c - w) + w
    a, b = th - ce, pk - ce                                           # (12)
    n = np.cross(a, b)                                                # (13)
    roll = np.arctan2(n[0], n[2])                                     # (14)
    q = float(np.linalg.norm(n) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    return {"yaw": float(np.degrees(yaw)), "pitch": float(np.degrees(pitch)), "roll": float(np.degrees(roll)), "normal": n,
            "quality": q, "len_a": float(np.linalg.norm(a)), "len_b": float(np.linalg.norm(b))}


class WristTracker:
    """Bọc wrist_angles: bỏ roll khi thumb/pinky không đáng tin (trùng nhau, quá gần lòng bàn tay, điểm không hợp lệ: cờ ok của thumb/pinky tắt khi hai camera lệch y > ngưỡng, thường là lúc 2D đang nhầm điểm)
    -> GIỮ roll cũ; làm mượt yaw/pitch/roll bằng EMA vòng (alpha = 1: không làm mượt).
    update(xyz, ok=None) -> dict(yaw, pitch, roll, roll_valid)."""

    def __init__(self, alpha: float = 0.5, min_quality: float = 0.6, min_len: float = 3.0):
        self.alpha, self.min_q, self.min_len = alpha, min_quality, min_len
        self.cur = None

    @staticmethod
    def _blend(old, new, a):
        d = (new - old + 180.0) % 360.0 - 180.0                       # góc ngắn nhất (tránh nhảy ở +-180)
        return (old + a * d + 180.0) % 360.0 - 180.0

    def update(self, xyz, ok=None):
        """Chưa có khung tin cậy nào: roll xuất 0 và roll_valid=False (không lấy roll từ khung xấu)."""
        r = wrist_angles(xyz)
        ok = np.ones(7, bool) if ok is None else np.asarray(ok, bool)
        roll_ok = bool(ok[0] and ok[4] and ok[PALM] and ok[WRIST] and r["quality"] >= self.min_q
                       and r["len_a"] >= self.min_len and r["len_b"] >= self.min_len)
        ang_ok = bool(ok[PALM] and ok[WRIST])
        new = {k: r[k] for k in ("yaw", "pitch", "roll")}
        if self.cur is None:
            self.cur = dict(new)
            if not roll_ok:
                self.cur["roll"] = 0.0                                # chưa có roll tin cậy: không lấy giá trị từ khung xấu
            return {**self.cur, "roll_valid": roll_ok}
        for k in ("yaw", "pitch"):
            if ang_ok:
                self.cur[k] = self._blend(self.cur[k], new[k], self.alpha)
        if roll_ok:
            self.cur["roll"] = self._blend(self.cur["roll"], new["roll"], self.alpha)
        return {**self.cur, "roll_valid": roll_ok}