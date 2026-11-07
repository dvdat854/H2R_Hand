"""Ghép toạ độ ảnh 2D của 2 camera thành toạ độ 3D (cm), theo mô hình trong bài viết của bạn.

Hệ trục: x sang TRÁI, y về phía TRƯỚC (dọc cẳng tay), z lên TRÊN. Gốc = giao điểm hai trục quang học.
  camera trên (cam1) nhìn xuống  -> ảnh cho (x, y)
  camera bên  (cam0) nhìn từ trái -> ảnh cho (y, z)
  y có ở CẢ HAI ảnh -> dùng để đối chiếu/đồng bộ (phần dư |y_trên - y_bên| nhỏ = hai ảnh khớp nhau) và lấy trung bình.
Mỗi camera được mô hình bằng pinhole đơn giản đặt ở khoảng cách `dist` (cm) so với gốc; độ sâu của từng điểm
(z với camera trên, x với camera bên) được hiệu chỉnh lặp vài vòng nên không cần giải giao điểm hai tia.
Muốn bỏ qua phối cảnh (mô hình trực giao) hãy đặt `scale` (cm trên mỗi pixel tại mặt phẳng bàn tay).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import List, Optional, Tuple

import numpy as np

IDX = {"x": 0, "y": 1, "z": 2}
POINT_NAMES = ["thumb", "index", "middle", "ring", "pinky", "palm", "wrist"]


def parse_axes(s: str) -> List[Tuple[str, float]]:
    """'x-,y-' -> [('x', -1), ('y', -1)]: pixel u (sang phải) ứng với trục nào và chiều dương/âm; sau đó pixel v (xuống dưới)."""
    parts = [p.strip() for p in s.split(",")]
    out = []
    if len(parts) != 2:
        raise ValueError(f"Cần đúng 2 phần dạng 'x-,y-', nhận được {s!r}")
    for p in parts:
        if len(p) != 2 or p[0] not in "xyz" or p[1] not in "+-":
            raise ValueError(f"Sai định dạng trục {p!r} (ví dụ x-, y+)")
        out.append((p[0], 1.0 if p[1] == "+" else -1.0))
    return out


@dataclass
class CamModel:
    name: str
    axes: List[Tuple[str, float]]          # [(trục ứng với u, dấu), (trục ứng với v, dấu)]
    depth_axis: str                        # trục dọc theo hướng nhìn: 'z' (camera trên) hoặc 'x' (camera bên)
    dist: float = 50.0                     # cm: khoảng cách camera -> gốc
    cam_sign: float = 1.0                  # +1: camera nằm ở phía dương của depth_axis
    width: int = 1280
    height: int = 720
    hfov_deg: float = 70.0                 # góc nhìn ngang (độ); dùng để suy ra tiêu cự
    scale: Optional[float] = None          # cm/pixel (trực giao); nếu đặt thì bỏ qua hfov và phối cảnh

    @property
    def f(self) -> float:
        return (self.width / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    def k(self, depth):
        """cm trên mỗi pixel ở độ sâu `depth`."""
        return depth / self.f if self.scale is None else np.full_like(np.asarray(depth, float), self.scale)


def check_setup(top: CamModel, side: CamModel) -> str:
    """Trả về tên trục chung (y). Báo lỗi nếu cách gán trục không hợp lệ."""
    a_t = {top.axes[0][0], top.axes[1][0]}
    a_s = {side.axes[0][0], side.axes[1][0]}
    if len(a_t) != 2 or len(a_s) != 2:
        raise ValueError("Mỗi camera phải gán hai trục khác nhau cho u và v")
    common = a_t & a_s
    if len(common) != 1:
        raise ValueError("Hai camera phải có đúng MỘT trục chung (y)")
    only_t, only_s = (a_t - common).pop(), (a_s - common).pop()
    if top.depth_axis != only_s or side.depth_axis != only_t:
        raise ValueError(f"Trục sâu không khớp: camera trên cần depth_axis={only_s}, camera bên cần depth_axis={only_t}")
    return common.pop()


def _plane(cam: CamModel, uv: np.ndarray, depth: np.ndarray) -> dict:
    cx, cy = cam.width / 2, cam.height / 2
    k = cam.k(depth)
    (au, su), (av, sv) = cam.axes
    return {au: su * (uv[:, 0] - cx) * k, av: sv * (uv[:, 1] - cy) * k}


def project(cam: CamModel, xyz: np.ndarray) -> np.ndarray:
    """(N,3) cm -> (N,2) pixel (dùng để kiểm thử và vẽ lại)."""
    depth = cam.dist - cam.cam_sign * xyz[:, IDX[cam.depth_axis]]
    k = cam.k(depth)
    (au, su), (av, sv) = cam.axes
    return np.stack([cam.width / 2 + su * xyz[:, IDX[au]] / k, cam.height / 2 + sv * xyz[:, IDX[av]] / k], 1)


def fuse(top: CamModel, side: CamModel, pt: np.ndarray, ps: np.ndarray, ct=None, cs=None,
         y_offset: float = 0.0, thr: float = 3.0, iters: int = 10) -> dict:
    """pt, ps: (N,2) pixel của CÙNG các điểm trên ảnh camera trên / bên. y_offset (cm) cộng vào y của camera bên.
    Trả về dict: xyz (N,3), res (N,) = y_trên - (y_bên + y_offset), ok (N,) = |res| <= thr, y_top, y_side."""
    common = check_setup(top, side)
    only_t = (set(IDX) - {a for a, _ in side.axes}).pop()          # trục chỉ camera trên thấy (x)
    only_s = (set(IDX) - {a for a, _ in top.axes}).pop()           # trục chỉ camera bên thấy (z)
    pt, ps = np.asarray(pt, float).reshape(-1, 2), np.asarray(ps, float).reshape(-1, 2)
    n = len(pt)
    depth_t, depth_s = np.full(n, top.dist), np.full(n, side.dist)
    for _ in range(iters):
        wt, ws = _plane(top, pt, depth_t), _plane(side, ps, depth_s)
        depth_t = top.dist - top.cam_sign * ws[only_s]
        depth_s = side.dist - side.cam_sign * wt[only_t]
    wt, ws = _plane(top, pt, depth_t), _plane(side, ps, depth_s)
    y_t, y_s = wt[common], ws[common] + y_offset
    wgt_t = np.ones(n) if ct is None else np.maximum(np.asarray(ct, float).reshape(-1), 1e-3)
    wgt_s = np.ones(n) if cs is None else np.maximum(np.asarray(cs, float).reshape(-1), 1e-3)
    xyz = np.zeros((n, 3))
    xyz[:, IDX[only_t]] = wt[only_t]
    xyz[:, IDX[only_s]] = ws[only_s]
    xyz[:, IDX[common]] = (wgt_t * y_t + wgt_s * y_s) / (wgt_t + wgt_s)
    res = y_t - y_s
    return dict(xyz=xyz, res=res, ok=np.abs(res) <= thr, y_top=y_t, y_side=y_s)


def estimate_y_offset(top: CamModel, side: CamModel, pt: np.ndarray, ps: np.ndarray) -> float:
    """Độ lệch hằng số giữa y của hai camera (gốc y của hai camera không trùng nhau). Dùng trung vị cho bền với điểm sai."""
    r = fuse(top, side, pt, ps, y_offset=0.0)["res"]
    return float(np.median(r))


def search_axes(top_t: CamModel, side_t: CamModel, pt: np.ndarray, ps: np.ndarray, top_k: int = 5) -> list:
    """Thử mọi cách gán trục/dấu và xếp theo độ khớp của y giữa hai camera (độ lệch trung vị sau khi bỏ độ lệch hằng số).
    LƯU Ý: chỉ phân biệt được hướng của trục y (và trục nào là y); dấu của x và z phải kiểm tra bằng cách di chuyển tay."""
    import copy
    names_t = [("x", "y"), ("y", "x")]
    names_s = [("y", "z"), ("z", "y")]
    out = []
    for (nu_t, nv_t), (nu_s, nv_s) in product(names_t, names_s):
        for s1, s2, s3, s4 in product((1.0, -1.0), repeat=4):
            t, s = copy.copy(top_t), copy.copy(side_t)
            t.axes, s.axes = [(nu_t, s1), (nv_t, s2)], [(nu_s, s3), (nv_s, s4)]
            try:
                check_setup(t, s)
            except ValueError:
                continue
            r = fuse(t, s, pt, ps)["res"]
            score = float(np.median(np.abs(r - np.median(r))))
            out.append((score, t.axes, s.axes))
    out.sort(key=lambda x: x[0])
    return out[:top_k]


def relative_to(xyz: np.ndarray, to: str) -> np.ndarray:
    """Đổi sang toạ độ tương đối so với cổ tay (điểm 6) hoặc tâm bàn tay (điểm 5). xyz: (7,3)."""
    if to == "none":
        return xyz
    return xyz - xyz[{"wrist": 6, "palm": 5}[to]]