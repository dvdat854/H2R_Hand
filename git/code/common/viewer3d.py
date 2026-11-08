"""Cửa sổ xem 3D của 7 điểm bàn tay (skeleton), xoay được bằng phím hoặc chuột. Chỉ dùng OpenCV + numpy.

Phím (bấm khi cửa sổ 3D hoặc cửa sổ camera đang được chọn):
    ← → hoặc A D   xoay trái / phải (quanh trục z)
    ↑ ↓ hoặc W S   xoay lên / xuống (nghiêng góc nhìn)
    + -            phóng to / thu nhỏ        (cuộn chuột cũng được)
    R              về góc nhìn mặc định
    V              ẩn / hiện cửa sổ 3D
Chuột: giữ nút trái và kéo để xoay.

Hệ trục: x sang TRÁI (đỏ), y về TRƯỚC (xanh lá), z lên TRÊN (xanh dương); đơn vị cm. Góc nhìn mặc định
(az=0, el=0) = đứng phía sau bàn tay nhìn về phía các đầu ngón. Văn bản chỉ dùng chữ không dấu vì cv2.putText không vẽ được tiếng Việt.
"""
from __future__ import annotations

import cv2
import numpy as np

SKELETON = [(5, 1), (5, 3), (6, 5), (4, 5), (2, 5), (0, 5)]        # giống data_pipeline.SKELETON
TIPS_ARC = [(0, 1), (1, 2), (2, 3), (3, 4)]                           # nét mảnh nối các đầu ngón cho dễ nhìn hình bàn tay
SHORT = ["th", "in", "mi", "ri", "pi", "pa", "wr"]
FINGER_LETTER = ["T", "I", "M", "R", "P"]
COLORS = [(80, 80, 255), (60, 160, 255), (60, 220, 255), (120, 220, 120), (255, 180, 80), (255, 255, 255), (200, 200, 200)]  # BGR

KEYS_LEFT = {2424832, 65361}
KEYS_UP = {2490368, 65362}
KEYS_RIGHT = {2555904, 65363}
KEYS_DOWN = {2621440, 65364}


class Viewer3D:
    def __init__(self, size: int = 640, az: float = 25.0, el: float = 20.0, extent_cm: float = 38.0,
                 name: str = "3D skeleton", step: float = 5.0):
        self.size, self.name, self.step = size, name, step
        self.az0, self.el0 = az, el
        self.az, self.el = az, el
        self.scale0 = size / extent_cm                                    # pixel / cm
        self.scale = self.scale0
        self.visible = True
        self._drag = None
        self._created = False

    # ------------------------------------------------------------------ điều khiển
    def reset(self):
        self.az, self.el, self.scale = self.az0, self.el0, self.scale0

    def rotate(self, d_az=0.0, d_el=0.0):
        self.az = (self.az + d_az + 180.0) % 360.0 - 180.0
        self.el = float(np.clip(self.el + d_el, -89.0, 89.0))

    def zoom(self, f):
        self.scale = float(np.clip(self.scale * f, self.scale0 * 0.3, self.scale0 * 4.0))

    def handle_key(self, k: int) -> bool:
        """k: mã phím từ cv2.waitKeyEx. Trả True nếu phím được viewer dùng."""
        if k < 0:
            return False
        c = chr(k).lower() if k < 256 else ""
        if k in KEYS_LEFT or c == "a":
            self.rotate(-self.step, 0)
        elif k in KEYS_RIGHT or c == "d":
            self.rotate(+self.step, 0)
        elif k in KEYS_UP or c == "w":
            self.rotate(0, +self.step)
        elif k in KEYS_DOWN or c == "s":
            self.rotate(0, -self.step)
        elif c in ("+", "="):
            self.zoom(1.1)
        elif c in ("-", "_"):
            self.zoom(1 / 1.1)
        elif c == "r":
            self.reset()
        elif c == "v":
            self.toggle()
        else:
            return False
        return True

    def toggle(self):
        self.visible = not self.visible
        if not self.visible and self._created:
            try:
                cv2.destroyWindow(self.name)
            except cv2.error:
                pass
            self._created = False

    def _on_mouse(self, event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._drag = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag = None
        elif event == cv2.EVENT_MOUSEMOVE and self._drag is not None:
            dx, dy = x - self._drag[0], y - self._drag[1]
            self._drag = (x, y)
            self.rotate(0.4 * dx, 0.4 * dy)                               # kéo phải: xoay phải; kéo xuống: nhìn từ trên xuống
        elif event == cv2.EVENT_MOUSEWHEEL:
            self.zoom(1.1 if flags > 0 else 1 / 1.1)

    # ------------------------------------------------------------------ chiếu / vẽ
    def project(self, pts: np.ndarray):
        """pts (N,3) cm -> (px (N,2), depth (N,)). Chiếu trực giao. depth lớn = xa người xem."""
        pts = np.asarray(pts, float)
        a, e = np.radians(self.az), np.radians(self.el)
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        x1 = np.cos(a) * x - np.sin(a) * y
        y1 = np.sin(a) * x + np.cos(a) * y
        u = -x1                                                           # x dương (bên trái bàn tay) hiện ở bên trái màn hình
        v = z * np.cos(e) + y1 * np.sin(e)
        d = y1 * np.cos(e) - z * np.sin(e)
        c = self.size / 2
        return np.stack([c + self.scale * u, c * 1.05 - self.scale * v], 1), d

    def _line(self, img, p, q, color, th=1):
        cv2.line(img, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), color, th, cv2.LINE_AA)

    def render(self, xyz=None, ok=None, state=None, angles=None) -> np.ndarray:
        """xyz (7,3) cm hoặc None; ok (7,) bool; state (5,) 0/1 (1 = gập); angles dict(yaw,pitch,roll,roll_valid)."""
        S = self.size
        img = np.full((S, S, 3), 28, np.uint8)
        # sàn (z = -15) và trục toạ độ ở gốc
        zf = -15.0
        g = np.arange(-20, 21, 5.0)
        for t in g:
            for a_, b_ in (((t, -20, zf), (t, 20, zf)), ((-20, t, zf), (20, t, zf))):
                pp, _ = self.project(np.array([a_, b_], float))
                self._line(img, pp[0], pp[1], (60, 60, 60) if t % 10 else (80, 80, 80))
        axes = np.array([[0, 0, 0], [8, 0, 0], [0, 8, 0], [0, 0, 8]], float)
        P, _ = self.project(axes)
        for j, (col, lab) in enumerate(zip([(70, 70, 255), (80, 220, 80), (255, 140, 60)], ["x(trai)", "y(truoc)", "z(tren)"]), 1):
            self._line(img, P[0], P[j], col, 2)
            cv2.putText(img, lab, tuple(np.round(P[j] + 4).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        if xyz is not None and np.all(np.isfinite(xyz)):
            xyz = np.asarray(xyz, float)
            P, D = self.project(xyz)
            okv = np.ones(7, bool) if ok is None else np.asarray(ok, bool)
            dmin, dmax = D.min() - 1, D.max() + 1
            near = lambda d: 1.0 - (d - dmin) / (dmax - dmin + 1e-6)     # 1 = gần, 0 = xa
            for (i, j) in sorted(SKELETON, key=lambda e: -(D[e[0]] + D[e[1]])):      # vẽ xa trước, gần sau
                self._line(img, P[i], P[j], (235, 235, 235), 2 + int(2 * near((D[i] + D[j]) / 2)))
            for (i, j) in TIPS_ARC:
                self._line(img, P[i], P[j], (110, 110, 110), 1)
            for k in sorted(range(7), key=lambda k: -D[k]):
                r = int(5 + 5 * near(D[k]))
                c = tuple(np.round(P[k]).astype(int))
                if okv[k]:
                    cv2.circle(img, c, r, COLORS[k], -1, cv2.LINE_AA)
                else:
                    cv2.circle(img, c, r, (0, 0, 255), 2, cv2.LINE_AA)       # viền đỏ rỗng = điểm không khớp giữa hai camera
                cv2.circle(img, c, r, (20, 20, 20), 1, cv2.LINE_AA)
                cv2.putText(img, SHORT[k], (c[0] + r + 2, c[1] - r), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS[k], 1, cv2.LINE_AA)
        else:
            cv2.putText(img, "cho du lieu 3D...", (S // 2 - 90, S // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1, cv2.LINE_AA)

        # trạng thái 5 ngón (ô đặc = gập) + góc cổ tay
        if state is not None:
            for i, ch in enumerate(FINGER_LETTER):
                x0 = 12 + i * 40
                cv2.rectangle(img, (x0, 12), (x0 + 32, 44), COLORS[i], -1 if int(state[i]) else 2, cv2.LINE_AA)
                cv2.putText(img, ch, (x0 + 9, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20) if int(state[i]) else COLORS[i], 2, cv2.LINE_AA)
            cv2.putText(img, "o dac = gap", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)
        if angles is not None:
            star = "" if angles.get("roll_valid", True) else "*"
            cv2.putText(img, f"yaw {angles['yaw']:.0f}  pitch {angles['pitch']:.0f}  roll {angles['roll']:.0f}{star}", (12, 84),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"az {self.az:.0f}  el {self.el:.0f}  zoom x{self.scale / self.scale0:.1f}", (S - 250, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)
        cv2.putText(img, "<- ->/A D: xoay trai phai   up/down/W S: xoay len xuong", (10, S - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(img, "+/-: zoom   R: dat lai   V: an/hien   keo chuot: xoay", (10, S - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
        return img

    def show(self, xyz=None, ok=None, state=None, angles=None):
        if not self.visible:
            return
        if not self._created:
            cv2.namedWindow(self.name, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(self.name, self._on_mouse)
            self._created = True
        cv2.imshow(self.name, self.render(xyz, ok, state, angles))