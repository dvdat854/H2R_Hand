"""Cánh tay robot ẢO điều khiển bằng bàn tay của bạn: chỉ dùng 5 trạng thái ngón (1 = gập) và 3 góc cổ tay (roll, pitch, yaw).

  # Trực tiếp từ hai webcam: thấy 2 camera (kèm điểm 2D) + cánh tay robot ảo; ghi lệnh điều khiển ra CSV
  python test\\run_robot_sim.py --ckpt ..\\data\\runs\\exp1\\best.pt --cam_side 0 --cam_top 1 --y_offset -0.40 --scale_top 0.0302 --scale_side 0.0317

  # Duyệt từng cặp ảnh cam0/cam1 trong dữ liệu bằng NHÃN COCO (không mô hình, không camera): n/b cặp sau/trước, Space tự chạy, xoay góc nhìn
  python test\\run_robot_sim.py --browse --frames all --y_offset -0.40 --scale_top 0.0302 --scale_side 0.0317

  # Phát lại từ file state3d.csv (do run_3d.py --state tạo ra) hoặc robot_cmd.csv: không cần camera
  python test\\run_robot_sim.py --replay ..\\..\\local\\out\\state3d.csv

Điều kiện chạy live: đã có finger_thr.json (python test\\run_3d.py ... --calib_thr), xem README mục 9.
Dữ liệu điều khiển xuất ra (mỗi khung): thumb index middle ring pinky (0/1), yaw, pitch, roll (độ)
  -> CSV  out_dir\\robot_cmd.csv      và (tuỳ chọn) --udp 127.0.0.1:9000 gửi JSON {"fingers":[..5..],"yaw":..,"pitch":..,"roll":..}
Dấu: yaw > 0 lệch sang TRÁI; pitch > 0 bàn tay ngẩng LÊN; roll = 0 lòng bàn tay úp, ±180 ngửa, -90 tư thế bắt tay.
Cánh tay ảo cỡ tay người (cổ tay -> đầu ngón giữa ~18 cm, cẳng tay ~28 cm). Góc được giới hạn theo tầm vận động cổ tay người
(--lim_pitch 80 --lim_yaw 40; --no_limit để tắt), số xuất ra là số đã giới hạn.
Gửi Arduino: thêm --com COM5 (hoặc --com dry để chỉ in lệnh): ngón '<n><a>' (1 út ... 5 cái; a 1 = gập), số ngón (đảo trạng thái, 1 út ... 5 cái), 'fbbb' / 'rccc' (010-170), 's0..s1300' quay cổ tay (0 úp, 1300 ngửa); xem hand_control.ino.
Thêm --view3d: mở thêm cửa sổ skeleton 3D (7 điểm, 5 ô ngón, góc cổ tay) cạnh cánh tay ảo (live và --browse); phím xoay/zoom áp dụng cho cả hai cửa sổ.
Cửa sổ robot: ← → ↑ ↓ (A D W S) hoặc kéo chuột để xoay, +/- phóng to, R đặt lại, V ẩn/hiện; q hoặc ESC thoát; replay: P tạm dừng.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(next(p / "common" for p in Path(__file__).resolve().parents if (p / "common").is_dir())))
for _p in Path(__file__).resolve().parents:                                       # arduino_link.py nằm ở code\control\arduino
    if (_p / "control" / "arduino").is_dir():
        sys.path.insert(0, str(_p / "control" / "arduino"))
        break

import argparse
import csv
import json
import socket
import time

import cv2
import numpy as np

from config import out_path
from fusion3d import estimate_y_offset, fuse
from hand_state import FINGERS, FingerState, WristTracker, _rx, _ry, _rz, load_thresholds
from config import Config
from run_3d import browse_dataset, build_cams, draw
from viewer3d import Viewer3D
from arduino_link import ArduinoController

# ----------------------------------------------------------------------------------------------- kích thước (cm), cỡ tay người
PALM_L = 8.5                                   # cổ tay -> hàng khớp đốt bàn tay
PALM_W = 8.6
WRIST_POS = np.array([0.0, -8.0, 0.0])         # vị trí khớp cổ tay trong cảnh (gần gốc toạ độ của hai camera)
FOREARM_L = 28.0
X = np.array([1.0, 0.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])
DOWN = -Z
# (x gốc ngón, [chiều dài 3 đốt], bề rộng, màu BGR đầu ngón)  trục x dương = bên trái (phía ngón cái)
FINGERS_GEO = [
    (3.2, (4.2, 2.5, 2.0), 1.9, (60, 160, 255)),    # trỏ
    (1.1, (4.6, 2.8, 2.1), 2.0, (60, 220, 255)),    # giữa
    (-1.1, (4.4, 2.7, 2.0), 1.9, (120, 220, 120)),  # nhẫn
    (-3.1, (3.5, 2.0, 1.8), 1.6, (255, 180, 80)),   # út
]
FLEX_ANG = np.radians([75.0, 95.0, 55.0])      # góc gập khớp (MCP, PIP, DIP) khi gập hẳn
THUMB_BASE = np.array([3.8, 1.5, 0.0])
THUMB_LEN = (4.2, 3.2, 2.8)
THUMB_ADD = np.radians([25.0, 20.0, 10.0])     # thu ngón cái vào phía lòng bàn tay (quanh z)
THUMB_DWN = np.radians([25.0, 40.0, 55.0])     # gập ngón cái xuống lòng bàn tay
C_METAL, C_DARK, C_ARM = (165, 165, 175), (95, 95, 105), (120, 110, 100)
THUMB_COLOR = (80, 80, 255)


# ----------------------------------------------------------------------------------------------- hình học
def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.asarray(v, float)


def rod(d, axis, th):
    """Quay vector d quanh trục (đơn vị) góc th (rad), công thức Rodrigues."""
    a, d = _unit(np.asarray(axis, float)), np.asarray(d, float)
    return d * np.cos(th) + np.cross(a, d) * np.sin(th) + a * np.dot(a, d) * (1 - np.cos(th))


def box(p0, p1, w0, h0, w1, h1, side, color):
    """Khối hộp (thon dần) từ p0 tới p1. Trả list mặt: (4 đỉnh, màu, tâm khối)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = _unit(p1 - p0)
    u = _unit(np.cross(side, d))
    s = _unit(np.cross(d, u))
    ring = lambda p, w, h: [p + s * w / 2 + u * h / 2, p - s * w / 2 + u * h / 2, p - s * w / 2 - u * h / 2, p + s * w / 2 - u * h / 2]
    A, B = ring(p0, w0, h0), ring(p1, w1, h1)
    quads = [(A[0], A[1], A[2], A[3]), (B[3], B[2], B[1], B[0]), (A[0], B[0], B[1], A[1]),
             (A[1], B[1], B[2], A[2]), (A[2], B[2], B[3], A[3]), (A[3], B[3], B[0], A[0])]
    c = (p0 + p1) / 2
    return [(np.array(q), color, c) for q in quads]


def hand_rotation(yaw_deg, pitch_deg, roll_deg):
    """Phép quay của bàn tay quanh cổ tay. Cùng quy ước với hand_state.wrist_angles: R = Rx(pitch) . Rz(-yaw) . Ry(roll)."""
    return _rx(np.radians(pitch_deg)) @ _rz(-np.radians(yaw_deg)) @ _ry(np.radians(roll_deg))


def hand_faces(flex):
    """Các mặt của bàn tay trong hệ cục bộ (gốc = cổ tay; x trái, y trước, z lên; úp lòng bàn tay). flex: 5 số 0..1."""
    f = []
    f += box([0, -1.5, 0], [0, 0.5, 0], 6.2, 4.6, 6.4, 3.2, X, C_DARK)                  # khớp cổ tay
    f += box([0, 0.5, 0], [0, PALM_L, 0], 7.8, 2.6, PALM_W, 2.4, X, C_METAL)            # lòng bàn tay
    for (x0, lens, wd, tipc), t in zip(FINGERS_GEO, flex[1:5]):
        p, cum = np.array([x0, PALM_L, 0.0]), 0.0
        for i, ln in enumerate(lens):
            cum += FLEX_ANG[i] * t
            d = np.array([0.0, np.cos(cum), -np.sin(cum)])                           # gập về phía lòng bàn tay (-z)
            q = p + d * ln
            f += box(p, q, wd, 1.6, wd * 0.9, 1.5, X, tipc if i == 2 else C_METAL)
            p = q
    p, d, t = THUMB_BASE.copy(), _unit(np.array([0.75, 0.66, 0.0])), flex[0]
    for i, ln in enumerate(THUMB_LEN):
        d = rod(d, Z, THUMB_ADD[i] * t)
        d = rod(d, np.cross(d, DOWN), THUMB_DWN[i] * t)
        q = p + d * ln
        f += box(p, q, 2.0 - 0.15 * i, 1.8, 1.9 - 0.15 * i, 1.7, np.cross(d, Z), THUMB_COLOR if i == 2 else C_METAL)
        p = q
    return f


def robot_faces(flex, yaw, pitch, roll):
    R = hand_rotation(yaw, pitch, roll)
    faces = box(WRIST_POS + [0, -FOREARM_L, 0], WRIST_POS + [0, -1.6, 0], 6.4, 4.8, 5.8, 4.2, X, C_ARM)      # cẳng tay cố định
    for v, col, c in hand_faces(flex):
        faces.append(((R @ v.T).T + WRIST_POS, col, R @ c + WRIST_POS))
    return faces


# ----------------------------------------------------------------------------------------------- cửa sổ robot
class RobotView(Viewer3D):
    CENTER = np.array([0.0, -10.0, 7.0])

    def __init__(self):
        super().__init__(size=720, az=35.0, el=20.0, extent_cm=54.0, name="Robot ao (q: thoat)")

    def view(self, pts):
        pts = np.asarray(pts, float) - self.CENTER
        a, e = np.radians(self.az), np.radians(self.el)
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        x1 = np.cos(a) * x - np.sin(a) * y
        y1 = np.sin(a) * x + np.cos(a) * y
        return np.stack([-x1, z * np.cos(e) + y1 * np.sin(e), y1 * np.cos(e) - z * np.sin(e)], 1)      # u (phải), v (lên), d (xa)

    def px(self, uvd):
        c = self.size / 2
        return np.stack([c + self.scale * uvd[:, 0], c * 1.05 - self.scale * uvd[:, 1]], 1)

    def render_robot(self, fingers, angles, flex_vis, note=""):
        S = self.size
        img = np.full((S, S, 3), 28, np.uint8)
        line = lambda p, q, col, th=1: cv2.line(img, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), col, th, cv2.LINE_AA)
        P = lambda pts: self.px(self.view(np.array(pts, float)))
        zf = -15.0
        for t in np.arange(-25, 26, 5.0):                                        # sàn
            for a_, b_ in (((t, -40, zf), (t, 20, zf)), ((-25, t - 15, zf), (25, t - 15, zf))):
                pp = P([a_, b_]); line(pp[0], pp[1], (60, 60, 60) if t % 10 else (80, 80, 80))
        ax = P([[0, 0, 0], [8, 0, 0], [0, 8, 0], [0, 0, 8]])
        for j, (col, lab) in enumerate(zip([(70, 70, 255), (80, 220, 80), (255, 140, 60)], ["x(trai)", "y(truoc)", "z(tren)"]), 1):
            line(ax[0], ax[j], col, 2)
            cv2.putText(img, lab, tuple(np.round(ax[j] + 4).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        # hai camera ảo (vẽ gần hơn thực tế 50 cm cho vừa khung hình)
        faces = []
        for pos, lab in (((28.0, 0, 0), "cam0 ben trai (~50cm)"), ((0, 0, 28.0), "cam1 tren (~50cm)")):
            pos = np.array(pos)
            pp = P([pos, [0, 0, 0]]); line(pp[0], pp[1], (90, 90, 90))
            tgt = -pos
            faces += box(pos, pos * 0.9, 5.0, 4.0, 5.0, 4.0, np.cross(tgt, [0, 1, 0]) if abs(tgt[1]) < 1e-6 else X, (110, 90, 70))
            faces += box(pos * 0.9, pos * 0.84, 2.5, 2.5, 3.0, 3.0, np.cross(tgt, [0, 1, 0]), (40, 40, 40))
            p2 = P([pos * 1.12])[0]
            cv2.putText(img, lab, (int(p2[0]) - 60, int(p2[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 170, 120), 1, cv2.LINE_AA)

        # cánh tay robot + bàn tay
        faces += robot_faces(flex_vis, angles["yaw"], angles["pitch"], angles["roll"])
        L = _unit(np.array([-0.35, 0.55, -0.75]))
        todo = []
        for verts, col, c in faces:
            n = np.cross(verts[1] - verts[0], verts[2] - verts[0])
            if np.dot(n, verts.mean(0) - c) < 0:
                n = -n
            n = _unit(n)
            vv = self.view(np.vstack([verts, verts.mean(0), verts.mean(0) + n]))
            nv = vv[5] - vv[4]
            if nv[2] >= 0:                                                       # mặt quay lưng về người xem
                continue
            shade = 0.35 + 0.65 * max(0.0, float(np.dot(_unit(nv), L)))
            todo.append((vv[:4, 2].mean(), self.px(vv[:4]), np.clip(np.array(col) * shade, 0, 255)))
        for _, poly, col in sorted(todo, key=lambda t: -t[0]):                    # xa trước, gần sau
            pts = np.round(poly).astype(np.int32)
            cv2.fillConvexPoly(img, pts, tuple(int(v) for v in col), cv2.LINE_AA)
            cv2.polylines(img, [pts], True, (25, 25, 25), 1, cv2.LINE_AA)

        for i, ch in enumerate("TIMRP"):                                          # 5 ô trạng thái ngón (đặc = gập)
            x0 = 12 + i * 40
            col = [THUMB_COLOR, *[g[3] for g in FINGERS_GEO]][i]
            on = int(fingers[i])
            cv2.rectangle(img, (x0, 12), (x0 + 32, 44), col, -1 if on else 2, cv2.LINE_AA)
            cv2.putText(img, ch, (x0 + 9, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20) if on else col, 2, cv2.LINE_AA)
        star = "" if angles.get("roll_valid", True) else "*"
        cv2.putText(img, "o dac = gap", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(img, f"yaw {angles['yaw']:.0f}  pitch {angles['pitch']:.0f}  roll {angles['roll']:.0f}{star}", (12, 84),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA)
        if note:
            cv2.putText(img, note, (12, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 180, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"az {self.az:.0f}  el {self.el:.0f}  zoom x{self.scale / self.scale0:.1f}", (S - 250, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)
        cv2.putText(img, "<- ->/A D: xoay trai phai   up/down/W S: xoay len xuong", (10, S - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(img, "+/-: zoom   R: dat lai   V: an/hien   keo chuot: xoay", (10, S - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
        return img

    def show_robot(self, fingers, angles, flex_vis, note=""):
        if not self.visible:
            return
        if not self._created:
            cv2.namedWindow(self.name, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(self.name, self._on_mouse)
            self._created = True
        cv2.imshow(self.name, self.render_robot(fingers, angles, flex_vis, note))


# ----------------------------------------------------------------------------------------------- lệnh điều khiển
class Command:
    """Giới hạn góc theo tầm vận động cổ tay người rồi xuất CSV / UDP."""

    def __init__(self, a, write_csv=True):
        self.lim = None if a.no_limit else (a.lim_yaw, a.lim_pitch)
        self.fh = self.w = self.sock = None
        if write_csv:
            self.path = Path(a.out) if a.out else Path(out_path("robot_cmd.csv"))
            self.fh = open(self.path, "w", newline="", encoding="utf-8-sig")
            self.w = csv.writer(self.fh)
            self.w.writerow(["time_s"] + [f"s_{n}" for n in FINGERS] + ["yaw_deg", "pitch_deg", "roll_deg", "roll_valid"])
        if a.udp:
            host, port = a.udp.rsplit(":", 1)
            self.sock, self.addr = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port))
        self.ard, self.raw = None, None
        if getattr(a, "com", None):                                              # gửi xuống Arduino qua cổng COM
            self.ard = ArduinoController(a.com, a.baud, a.lim_yaw, a.lim_pitch, a.com_invert, a.com_dz, a.com_min_dt, dz_s=a.com_dz_s,
                                       hand_frame=(a.com_frame == "hand"), noise=a.com_noise, jump=a.com_jump, relock=a.com_relock, center_after=a.com_center_after,
                                       finger_stable=a.com_finger_stable)

    def apply(self, yaw, pitch, roll):
        self.raw = (yaw, pitch, roll)                                            # góc thô (chưa kẹp) cho bộ chống nhiễu của Arduino
        if self.lim:
            yaw, pitch = float(np.clip(yaw, -self.lim[0], self.lim[0])), float(np.clip(pitch, -self.lim[1], self.lim[1]))
        return yaw, pitch, roll

    def send(self, t, fingers, ang):
        if self.w:
            self.w.writerow([f"{t:.3f}"] + [int(v) for v in fingers] + [f"{ang['yaw']:.1f}", f"{ang['pitch']:.1f}", f"{ang['roll']:.1f}", int(ang["roll_valid"])])
        if self.sock:
            msg = {"t": round(t, 3), "fingers": [int(v) for v in fingers], "yaw": round(ang["yaw"], 1), "pitch": round(ang["pitch"], 1),
                   "roll": round(ang["roll"], 1), "roll_valid": bool(ang["roll_valid"])}
            self.sock.sendto(json.dumps(msg).encode(), self.addr)
        if self.ard:
            raw = dict(ang)
            if getattr(self, "raw", None) is not None:
                raw["yaw"], raw["pitch"], raw["roll"] = self.raw
            self.ard.update(fingers, raw)

    def close(self):
        if self.ard:
            self.ard.close()
        if self.fh:
            self.fh.close()
            print("Đã ghi lệnh điều khiển:", self.path.resolve())


def smooth_flex(vis, target, k=0.35):
    return vis + (np.asarray(target, float) - vis) * k                          # ngón gập/duỗi mượt (chỉ để hiển thị)


def make_skeleton(a):
    """Cửa sổ skeleton 3D (7 điểm) đi kèm cánh tay ảo khi có --view3d; không có thì trả None."""
    return Viewer3D(name="3D skeleton") if getattr(a, "view3d", False) else None


def keys_both(view, skel, k):
    """Chuyển phím cho cả cửa sổ robot và cửa sổ skeleton (xoay / zoom / R / V áp dụng cho cả hai)."""
    used = view.handle_key(k)
    if skel is not None:
        used = skel.handle_key(k) or used
    return used


def cams_panel(text):
    img = np.full((360, 1280, 3), 30, np.uint8)
    cv2.putText(img, text, (20, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (170, 170, 170), 2, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------------------------- phát lại từ CSV
def run_replay(a):
    rows = list(csv.DictReader(open(a.replay, encoding="utf-8-sig")))
    if not rows:
        raise SystemExit("File CSV rỗng")
    cmd = Command(a, write_csv=bool(a.out))
    view = RobotView()
    if getattr(a, "view3d", False):
        print("Lưu ý: --view3d không dùng được với --replay (file CSV không có toạ độ 7 điểm).")
    vis, i, paused = np.zeros(5), 0, False
    dt = 1.0 / a.fps
    print("Phát lại", len(rows), "dòng. P tạm dừng, q/ESC thoát.")
    last = 0.0
    while True:
        r = rows[i % len(rows)]
        fingers = [int(float(r[f"s_{n}"])) for n in FINGERS]
        yaw, pitch, roll = cmd.apply(float(r["yaw_deg"]), float(r["pitch_deg"]), float(r["roll_deg"]))
        ang = {"yaw": yaw, "pitch": pitch, "roll": roll, "roll_valid": int(float(r.get("roll_valid", 1))) == 1}
        vis = smooth_flex(vis, fingers)
        view.show_robot(fingers, ang, vis, f"replay {i % len(rows) + 1}/{len(rows)}" + ("  (tam dung)" if paused else ""))
        cv2.imshow("2 camera", cams_panel("replay: khong co camera"))
        t = time.perf_counter()
        if not paused and t - last >= dt:
            last = t
            cmd.send(i * dt, fingers, ang)
            i += 1
        k = cv2.waitKeyEx(15)
        if view.handle_key(k):
            continue
        if 0 <= k < 256 and chr(k).lower() == "p":
            paused = not paused
        if 0 <= k < 256 and k in (ord("q"), 27):
            break
    cmd.close(); cv2.destroyAllWindows()


# ----------------------------------------------------------------------------------------------- duyệt cặp ảnh bằng nhãn COCO
class _SinkRobot:
    def __init__(self, a):
        self.view, self.cmd, self.vis = RobotView(), Command(a, write_csv=False), np.zeros(5)
        self.skel = make_skeleton(a)

    def _ang(self, it):
        w = it["ang"]
        yaw, pitch, roll = self.cmd.apply(w["yaw"], w["pitch"], w["roll"])
        return {"yaw": yaw, "pitch": pitch, "roll": roll, "roll_valid": w["roll_valid"]}

    def on_change(self, it):
        self.cmd.send(0.0, it["fingers"], self._ang(it))                        # chỉ gửi UDP khi có --udp

    def show(self, it):
        self.vis = smooth_flex(self.vis, it["fingers"])
        self.view.show_robot(it["fingers"], self._ang(it), self.vis, f"frame {it['frame']} ({it['i'] + 1}/{it['n']})")
        if self.skel is not None:
            self.skel.show(it["xyz"], it["ok"], it["fingers"], it["ang"])

    def handle_key(self, k):
        return keys_both(self.view, self.skel, k)


def run_browse(a):
    browse_dataset(a, Config(), _SinkRobot(a))


# ----------------------------------------------------------------------------------------------- trực tiếp từ 2 webcam
def run_live(a):
    from estimator import HandPoseEstimator
    tp = Path(a.thr_file) if a.thr_file else Path(out_path("finger_thr.json"))
    if not tp.exists():
        raise SystemExit(f"Chưa có file ngưỡng ngón tay {tp}. Chạy trước: python test\\run_3d.py --source model --ckpt ... --frames all --calib_thr")
    est = HandPoseEstimator(a.ckpt)
    fstate, wtrack = FingerState(load_thresholds(tp)), WristTracker(alpha=a.ang_alpha)

    def open_cam(idx):
        import os
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        if not cap.isOpened():
            raise SystemExit(f"Không mở được camera {idx}")
        return cap
    cs_, ct_ = open_cam(a.cam_side), open_cam(a.cam_top)
    cmd, view, skel = Command(a), RobotView(), make_skeleton(a)
    xyz = okp = None
    top = side = None
    y_off = None if a.y_offset == "auto" else float(a.y_offset)
    calib, vis, raw_ang = [], np.zeros(5), None
    fingers, ang = [0] * 5, {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "roll_valid": False}
    t0, last = time.perf_counter(), 0.0
    print("q/ESC để thoát. " + ("Đang ước lượng độ lệch y trong 30 khung đầu (đặt tay yên)..." if y_off is None else ""))
    while True:
        ok1, fs = cs_.read(); ok2, ft = ct_.read()
        if not (ok1 and ok2):
            break
        if top is None:
            top, side = build_cams(a, ft.shape[1], ft.shape[0])
            side.width, side.height = fs.shape[1], fs.shape[0]
        ps, cs = est.predict(fs); pt, ct = est.predict(ft)
        note, okm = "", None
        if y_off is None:
            calib.append(estimate_y_offset(top, side, pt, ps))
            note = f"hieu chuan y_offset {len(calib)}/30"
            if len(calib) >= 30:
                y_off = float(np.median(calib)); print(f"Độ lệch gốc y: {y_off:.2f} cm")
        else:
            r = fuse(top, side, pt, ps, ct, cs, y_off, a.thr)
            okm = r["ok"]
            xyz, okp = r["xyz"], r["ok"]
            fingers = fstate.update(r["xyz"], r["ok"])
            w = wtrack.update(r["xyz"], r["ok"])
            yaw, pitch, roll = cmd.apply(w["yaw"], w["pitch"], w["roll"])
            ang = {"yaw": yaw, "pitch": pitch, "roll": roll, "roll_valid": w["roll_valid"]}
            raw_ang = w
            t = time.perf_counter() - t0
            cmd.send(t, fingers, ang)
            if a.print_hz <= 0 or t - last >= 1.0 / a.print_hz:
                last = t
                print(f"ngón {''.join(map(str, fingers))} | yaw {yaw:.0f} pitch {pitch:.0f} roll {roll:.0f}{'' if w['roll_valid'] else '*'}", flush=True)
        vis = smooth_flex(vis, fingers)
        both = np.hstack([cv2.resize(draw(fs, ps, "cam0 ben (trai)", None, okm), (640, 360)),
                          cv2.resize(draw(ft, pt, "cam1 tren", None, okm), (640, 360))])
        cv2.imshow("2 camera", both)
        view.show_robot(fingers, ang, vis, note)
        if skel is not None:
            skel.show(xyz, okp, fingers, raw_ang if xyz is not None else None)
        k = cv2.waitKeyEx(1)
        if keys_both(view, skel, k):
            continue
        if 0 <= k < 256 and k in (ord("q"), 27):
            break
    cmd.close(); cs_.release(); ct_.release(); cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", help="best.pt (live)")
    ap.add_argument("--browse", action="store_true", help="duyệt từng cặp ảnh cam0/cam1 trong dữ liệu bằng NHÃN COCO (không mô hình, không camera)")
    ap.add_argument("--frames", default="all", help="browse: vd 100-140 hoặc 5,9,12 hoặc all")
    ap.add_argument("--side_cam", default="cam0", help="browse: tên camera BÊN trong dữ liệu"); ap.add_argument("--top_cam", default="cam1")
    ap.add_argument("--replay", default=None, help="phát lại từ CSV (state3d.csv / robot_cmd.csv), không cần camera")
    ap.add_argument("--fps", type=float, default=15.0, help="replay / browse (Space): số dòng hoặc cặp ảnh mỗi giây")
    ap.add_argument("--cam_side", type=int, default=0); ap.add_argument("--cam_top", type=int, default=1)
    ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=720)
    g = ap.add_argument_group("hình học camera (giống run_3d.py)")
    g.add_argument("--dist", type=float, default=50.0)
    g.add_argument("--dist_top", type=float, default=None); g.add_argument("--dist_side", type=float, default=None)
    g.add_argument("--hfov", type=float, default=70.0)
    g.add_argument("--hfov_top", type=float, default=None); g.add_argument("--hfov_side", type=float, default=None)
    g.add_argument("--scale_top", type=float, default=None); g.add_argument("--scale_side", type=float, default=None)
    g.add_argument("--top_axes", default="x-,y-"); g.add_argument("--side_axes", default="z-,y+")
    g.add_argument("--y_offset", default="0", help="cm, hoặc 'auto'")
    ap.add_argument("--thr", type=float, default=3.0)
    ap.add_argument("--thr_file", default=None, help="finger_thr.json (mặc định out_dir\\finger_thr.json)")
    ap.add_argument("--ang_alpha", type=float, default=0.5, help="làm mượt góc cổ tay (1 = không mượt)")
    ap.add_argument("--lim_yaw", type=float, default=40.0); ap.add_argument("--lim_pitch", type=float, default=80.0)
    ap.add_argument("--no_limit", action="store_true", help="không giới hạn yaw/pitch theo tầm vận động cổ tay người")
    ap.add_argument("--udp", default=None, help="gửi JSON mỗi khung tới host:port, ví dụ 127.0.0.1:9000")
    g2 = ap.add_argument_group("gửi xuống Arduino qua COM (xem arduino_link.py)")
    g2.add_argument("--com", default=None, help="cổng COM của Arduino, ví dụ COM5; 'dry' = chỉ in lệnh, không cần Arduino")
    g2.add_argument("--baud", type=int, default=9600, help="phải khớp Serial.begin trong hand_control.ino (9600)")
    g2.add_argument("--com_invert", default="pitch", help="đảo chiều servo: pitch = f, yaw = r, roll = s; ví dụ pitch,yaw. Mặc định pitch (đã đảo f). Muốn không đảo gì: --com_invert none")
    g2.add_argument("--com_dz", type=int, default=2, help="vùng chết: chỉ gửi f/r/s khi giá trị đổi từ ngần này đơn vị trở lên")
    g2.add_argument("--com_dz_s", type=int, default=14, help="vùng chết cho lệnh s (0..1300): chỉ gửi khi đổi từ ngần này trở lên (14 ~ 2 độ bàn tay)")
    g2.add_argument("--com_frame", choices=["hand", "world"], default="hand",
                    help="hand (mặc định): f, r tính trong hệ bàn tay quay theo roll (úp / ngửa cho số đo ngược nhau); world: dùng thẳng pitch/yaw thế giới")
    g2.add_argument("--com_noise", choices=["off", "skip", "center"], default="skip",
                    help="chống nhiễu: skip = bỏ qua mẫu nhảy quá lớn / ngoài biên; center = thêm: nhiễu kéo dài thì chạy về giữa; off = tắt")
    g2.add_argument("--com_jump", type=float, default=50.0, help="nhảy tối đa (độ) giữa hai khung của pitch/yaw (roll: 2.4 lần); lớn hơn = nhiễu")
    g2.add_argument("--com_relock", type=int, default=6, help="số khung ổn định liên tiếp để chấp nhận một cú nhảy lớn là chuyển động thật")
    g2.add_argument("--com_center_after", type=int, default=10, help="(chế độ center) số khung nhiễu liên tiếp thì chạy về giữa")
    g2.add_argument("--com_finger_stable", type=int, default=3, help="số khung liên tiếp trạng thái ngón phải ổn định mới gửi")
    g2.add_argument("--com_min_dt", type=float, default=0.05, help="giây tối thiểu giữa hai lệnh cùng một động cơ")
    ap.add_argument("--view3d", action="store_true", help="mở thêm cửa sổ skeleton 3D (7 điểm) cạnh cánh tay ảo (live và --browse)")
    ap.add_argument("--print_hz", type=float, default=5.0, help="live: số lần in/giây (0 = mọi khung)")
    ap.add_argument("--out", default=None, help="file CSV lệnh điều khiển (mặc định out_dir\\robot_cmd.csv; replay chỉ ghi khi có --out)")
    a = ap.parse_args()
    if a.browse:
        run_browse(a)
    elif a.replay:
        run_replay(a)
    else:
        if not a.ckpt:
            ap.error("cần --browse, --replay <file.csv> hoặc --ckpt (live)")
        run_live(a)


if __name__ == "__main__":
    main()