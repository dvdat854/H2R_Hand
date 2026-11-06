"""Các mô hình nhận diện bàn tay CÓ SẴN dùng làm mốc so sánh. Cùng giao diện với mô hình tự đào tạo:

    pred.predict(frame_bgr, box=None) -> (pts (7,2) px, conf (7,), found: bool)
    thứ tự 7 điểm như nhãn của bạn: thumb, index, middle, ring, pinky, palm, wrist

Lưu ý quan trọng: OpenCV KHÔNG có sẵn mô hình bàn tay trong thư viện; thứ "có sẵn" gần nhất là mô hình
OpenPose-hand (21 điểm) chạy bằng cv2.dnn. Cần tải 2 file (một lần, ~140 MB), đặt vào thư mục H2R_Hand/driver/models/:
    pose_deploy.prototxt   https://raw.githubusercontent.com/CMU-Perceptual-Computing-Lab/openpose/master/models/hand/pose_deploy.prototxt
    pose_iter_102000.caffemodel   http://posefs1.perception.cs.cmu.edu/OpenPose/models/hand/pose_iter_102000.caffemodel
(đường dẫn có thể đổi theo thời gian; nếu tải lỗi hãy tìm "openpose hand caffemodel").
Mốc thứ hai (tuỳ chọn, phổ biến nhất hiện nay): MediaPipe Hands  ->  pip install mediapipe

Quy đổi 21 điểm -> 7 điểm: 5 đầu ngón = điểm 4,8,12,16,20; cổ tay = điểm 0;
"tâm bàn tay" = trung bình các điểm 0,5,9,13,17 (gốc 4 ngón + cổ tay). Định nghĩa này có thể KHÁC cách bạn gắn
nhãn "palm" nên chỉ số chính được tính trên 6 điểm (không có palm); palm báo riêng.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import os
from config import ROOT

PROJ = next((p for p in Path(__file__).resolve().parents if p.name == "H2R_Hand"), ROOT.parent)  

from data_pipeline import K, KEYPOINT_NAMES, SKELETON

TIPS = [4, 8, 12, 16, 20]
PALM_IDS = [0, 5, 9, 13, 17]
COLS_BGR = [(60, 60, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 255, 0), (255, 0, 255), (255, 80, 80)]
NOT_FOUND = (np.zeros((K, 2), np.float32), np.zeros(K, np.float32), False)


def to7(lm: np.ndarray, conf: np.ndarray):
    """lm (21,2), conf (21,) -> pts (7,2), conf (7,)."""
    p = np.zeros((K, 2), np.float32)
    c = np.zeros(K, np.float32)
    for k, i in enumerate(TIPS):
        p[k], c[k] = lm[i], conf[i]
    p[5], c[5] = lm[PALM_IDS].mean(0), conf[PALM_IDS].mean()
    p[6], c[6] = lm[0], conf[0]
    return p, c


def gt_box(kp: np.ndarray, w: int, h: int, margin: float = 1.4):
    """Hộp vuông quanh bàn tay lấy từ NHÃN (chỉ dùng cho chế độ 'oracle' của OpenPose)."""
    x0, y0, x1, y1 = kp[:, 0].min(), kp[:, 1].min(), kp[:, 0].max(), kp[:, 1].max()
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0, 32) * margin / 2
    return (int(max(cx - s, 0)), int(max(cy - s, 0)), int(min(cx + s, w)), int(min(cy + s, h)))


class Ours:
    """Mô hình tự đào tạo (bọc HandPoseEstimator)."""
    name = "Mo hinh tu dao tao"
    uses_box = False

    def __init__(self, ckpt: str):
        from estimator import HandPoseEstimator          # nạp torch tại đây
        self.est = HandPoseEstimator(ckpt)
        self.cfg = self.est.cfg
        self.n_params = sum(p.numel() for p in self.est.model.parameters())
        self.size_mb = Path(ckpt).stat().st_size / 1e6
        self.device = str(self.est.dev)

    def predict(self, frame, box=None):
        pts, conf = self.est.predict(frame)
        return pts.astype(np.float32), conf.astype(np.float32), True


class OpenPoseHand:
    """OpenPose-hand chạy bằng cv2.dnn (CPU). crop='none': đưa cả khung hình vào (cách dùng thực tế);
    crop='gt': cắt sẵn quanh tay theo NHÃN (oracle - có lợi thế gian lận cho mốc, dùng để xem mốc tốt nhất có thể)."""
    uses_box = True

    def __init__(self, proto: str, weights: str, thr: float = 0.1, crop: str = "none", in_h: int = 368):
        for f in (proto, weights):
            if not Path(f).exists():
                raise SystemExit(f"Thiếu file mô hình OpenPose: {f}\nXem hướng dẫn tải ở đầu file baselines.py")
        if not hasattr(cv2.dnn, "readNetFromCaffe"):
            raise SystemExit(f"Bản OpenCV {cv2.__version__} không còn đọc được mô hình Caffe (OpenPose).\n"
                             "Cài bản cũ hơn:  pip uninstall -y opencv-python opencv-python-headless  &&  pip install opencv-python==4.10.0.84\n"
                             "Hoặc bỏ OpenPose và chỉ so với MediaPipe:  thêm --no_openpose --mediapipe")
        self.net = cv2.dnn.readNetFromCaffe(proto, weights)
        self.thr, self.crop, self.in_h = thr, crop, in_h
        self.name = "OpenCV OpenPose" + (" (oracle crop)" if crop == "gt" else " (khung day du)")
        self.size_mb = Path(weights).stat().st_size / 1e6
        self.n_params, self.device = None, "cpu (cv2.dnn)"

    def predict(self, frame, box=None):
        x0 = y0 = 0
        img = frame
        if self.crop == "gt" and box is not None:
            x0, y0, x1, y1 = box
            img = frame[y0:y1, x0:x1]
        h, w = img.shape[:2]
        in_w = max(32, int(round(self.in_h * w / h / 8)) * 8)
        blob = cv2.dnn.blobFromImage(img, 1.0 / 255, (in_w, self.in_h), (0, 0, 0), swapRB=False, crop=False)
        self.net.setInput(blob)
        out = self.net.forward()                                    # (1, 22, H', W')
        oh, ow = out.shape[2:]
        lm = np.zeros((21, 2), np.float32)
        cf = np.zeros(21, np.float32)
        for i in range(21):
            _, c, _, pt = cv2.minMaxLoc(out[0, i])
            lm[i] = (x0 + w * pt[0] / ow, y0 + h * pt[1] / oh)
            cf[i] = c
        pts, conf = to7(lm, cf)
        found = float(conf[[0, 1, 2, 3, 4, 6]].mean()) >= self.thr
        return pts, conf, found


class MediaPipeHand:
    """MediaPipe Hands (CPU). static=True: phát hiện lại từng ảnh; static=False: có theo dõi giữa các khung (video).
    Tự chọn API: bản cũ (mp.solutions) hoặc bản mới (Tasks, cần file models/hand_landmarker.task)."""
    uses_box = False
    name = "MediaPipe Hands"

    def __init__(self, static: bool = True, thr: float = 0.3, model_path: str = str(PROJ / "driver" / "models" / "hand_landmarker.task")):
        try:
            import mediapipe as mp
        except ImportError:
            raise SystemExit("Chưa cài mediapipe:  pip install mediapipe")
        self.mp, self.static, self.ts = mp, static, 0
        self.n_params, self.size_mb, self.device = None, None, "cpu (mediapipe)"
        if hasattr(mp, "solutions"):                              # API cũ
            self.legacy = True
            self.h = mp.solutions.hands.Hands(static_image_mode=static, max_num_hands=1, model_complexity=1,
                                              min_detection_confidence=thr, min_tracking_confidence=0.5)
            return
        self.legacy = False                                       # API mới (Tasks)
        if not Path(model_path).exists():
            raise SystemExit(f"Bản mediapipe này dùng API mới và cần file mô hình: {model_path}\n"
                             "Tải về (một lần):  https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                             "hand_landmarker/float16/1/hand_landmarker.task\n"
                             "rồi đặt vào thư mục models\\  (hoặc dùng --mp_model đường_dẫn).\n"
                             "Cách khác: pip install mediapipe==0.10.14  (còn API cũ, cần Python 3.9-3.12)")
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        mode = vision.RunningMode.IMAGE if static else vision.RunningMode.VIDEO
        opts = vision.HandLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=str(model_path)),
                                            running_mode=mode, num_hands=1, min_hand_detection_confidence=thr)
        self.h = vision.HandLandmarker.create_from_options(opts)

    def predict(self, frame, box=None):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.legacy:
            res = self.h.process(rgb)
            if not res.multi_hand_landmarks:
                return NOT_FOUND
            marks = res.multi_hand_landmarks[0].landmark
            sc = float(res.multi_handedness[0].classification[0].score)
        else:
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            if self.static:
                res = self.h.detect(img)
            else:
                self.ts += 33                                     # mốc thời gian phải tăng dần
                res = self.h.detect_for_video(img, self.ts)
            if not res.hand_landmarks:
                return NOT_FOUND
            marks = res.hand_landmarks[0]
            sc = float(res.handedness[0][0].score) if res.handedness else 1.0
        lm = np.array([[l.x * w, l.y * h] for l in marks], np.float32)
        return (*to7(lm, np.full(21, sc, np.float32)), True)


def add_baseline_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("mô hình mốc")
    g.add_argument("--proto", default=str(PROJ / "driver" / "models" / "pose_deploy.prototxt"))
    g.add_argument("--weights", default=str(PROJ / "driver" / "models" / "pose_iter_102000.caffemodel"))
    g.add_argument("--no_openpose", action="store_true", help="bỏ OpenPose của OpenCV")
    g.add_argument("--op_crop", choices=["none", "gt", "both"], default="none",
                   help="none = cả khung hình; gt = cắt sẵn quanh tay theo nhãn (oracle); both = chạy cả hai")
    g.add_argument("--op_thr", type=float, default=0.1, help="conf trung bình thấp hơn mức này = coi như không tìm thấy tay")
    g.add_argument("--mediapipe", action="store_true", help="thêm MediaPipe Hands làm mốc")
    g.add_argument("--mp_thr", type=float, default=0.3)
    g.add_argument("--mp_model", default=str(PROJ / "driver" / "models" / "hand_landmarker.task"),help="file mô hình cho mediapipe bản mới (API Tasks); bản cũ không cần")


def build_baselines(a, static: bool) -> list:
    out = []
    if not a.no_openpose:
        for crop in (["none", "gt"] if a.op_crop == "both" else [a.op_crop]):
            out.append(OpenPoseHand(a.proto, a.weights, a.op_thr, crop))
    if a.mediapipe:
        out.append(MediaPipeHand(static, a.mp_thr, a.mp_model))
    return out


def draw_panel(frame, pts, conf, found, title: str, ms: float = None, thr: float = 0.3):
    """Vẽ khung xương lên bản sao của khung hình, kèm tên mô hình và thời gian."""
    img = frame.copy()
    if found:
        for i, j in SKELETON:
            cv2.line(img, tuple(map(int, pts[i])), tuple(map(int, pts[j])), (255, 255, 255), 2, cv2.LINE_AA)
        for k in range(K):
            cv2.circle(img, tuple(map(int, pts[k])), 8, COLS_BGR[k], -1 if conf[k] >= thr else 2, cv2.LINE_AA)
    txt = title + ("" if found else "  | KHONG TIM THAY TAY") + (f" | {ms:.0f} ms" if ms is not None else "")
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 0) if found else (0, 0, 255), 2, cv2.LINE_AA)
    return img


def time_predictor(pred, frame, box=None, n: int = 60, warm: int = 8) -> float:
    for _ in range(warm):
        pred.predict(frame, box)
    t = time.perf_counter()
    for _ in range(n):
        pred.predict(frame, box)
    return (time.perf_counter() - t) / n * 1000