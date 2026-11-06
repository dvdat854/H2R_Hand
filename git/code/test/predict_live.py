"""Dự đoán keypoint bàn tay trên webcam hoặc ảnh/thư mục ảnh.

    python predict_live.py --ckpt runs/exp1/best.pt                    # webcam số 0
    python predict_live.py --ckpt runs/exp1/best.pt --cam 1 --smooth ema
    python predict_live.py --ckpt runs/exp1/best.pt --source D:\\anh_test --out kq   # ảnh hoặc thư mục ảnh
    python predict_live.py --ckpt runs/exp1/best.pt --print            # in toạ độ từng khung (để nối vào robot)
    python predict_live.py --ckpt D:/0_HT/A_DATN/H2R_Hand/git/data/runs/exp1/best.pt --print dùng bộ thu gọn chỉ để chạy

Phím (webcam): q/ESC thoát | s lưu ảnh | f đổi bộ lọc làm mượt | h ẩn/hiện chữ
Vòng tròn rỗng = độ tin cậy (conf) thấp hơn ngưỡng --thr: nên bỏ qua kết quả đó trong điều khiển robot.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(next(p / "common" for p in Path(__file__).resolve().parents if (p / "common").is_dir())))

from data_pipeline import K, KEYPOINT_NAMES, SKELETON
from estimator import HandPoseEstimator
from utils import FpsMeter, make_filter

COLS_BGR = [(60, 60, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 255, 0), (255, 0, 255), (255, 80, 80)]


def draw_pose(frame, pts, conf, thr, text=True):
    for i, j in SKELETON:
        cv2.line(frame, tuple(map(int, pts[i])), tuple(map(int, pts[j])), (255, 255, 255), 2, cv2.LINE_AA)
    for k in range(K):
        p = tuple(map(int, pts[k]))
        cv2.circle(frame, p, 8, COLS_BGR[k], -1 if conf[k] >= thr else 2, cv2.LINE_AA)
        if text:
            cv2.putText(frame, f"{KEYPOINT_NAMES[k][:2]} {conf[k]:.2f}", (p[0] + 10, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)


def run_images(est, a):
    src = Path(a.source)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")) if src.is_dir() else [src]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        frame = cv2.imread(str(f))
        if frame is None:
            print("Không đọc được", f)
            continue
        pts, conf = est.predict(frame)
        draw_pose(frame, pts, conf, a.thr or est.cfg.conf_thr)
        cv2.imwrite(str(out / f.name), frame)
        print(f.name, " ".join(f"{KEYPOINT_NAMES[k][:2]}=({pts[k, 0]:.0f},{pts[k, 1]:.0f};{conf[k]:.2f})" for k in range(K)))
    print(f"Đã lưu {len(files)} ảnh vào {out.resolve()}")


def run_webcam(est, a):
    cfg = est.cfg
    thr = a.thr if a.thr is not None else cfg.conf_thr
    kinds = ["oneeuro", "ema", "none"]
    kind = a.smooth or cfg.smooth
    filt = make_filter(kind, cfg)
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(a.cam if a.cam is not None else cfg.cam, backend)
    if not cap.isOpened():
        raise SystemExit("Không mở được camera. Thử --cam 1, hoặc đóng ứng dụng khác đang dùng camera.")
    if not a.no_mjpg:                      # MJPG thường cho FPS cao hơn nhiều so với định dạng mặc định của webcam
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width or cfg.cam_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height or cfg.cam_h)
    cap.set(cv2.CAP_PROP_FPS, a.fps)
    print(f"Camera báo: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
          f"@ {cap.get(cv2.CAP_PROP_FPS):.0f} FPS (giá trị camera tự khai, có thể khác thực tế)")
    fps, text, n = FpsMeter(), True, 0
    last_print = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        pts, conf = est.predict(frame)
        ms = (time.perf_counter() - t0) * 1000
        if filt is not None:
            pts = filt(pts).astype(np.float32)
        if a.print and (a.print_hz <= 0 or (time.perf_counter() - last_print) >= 1.0 / a.print_hz):
            last_print = time.perf_counter()
            print(" ".join(f"{pts[k, 0]:.1f},{pts[k, 1]:.1f},{conf[k]:.2f}" for k in range(K)), flush=True)
        draw_pose(frame, pts, conf, thr, text)
        if a.mirror:
            frame = cv2.flip(frame, 1)
        if text:
            cv2.putText(frame, f"{fps.tick():.0f} FPS tong | mo hinh {ms:.0f} ms | loc: {kind} | vong rong = conf<{thr}", (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
        cv2.imshow("Hand keypoints (q de thoat)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("s"):
            cv2.imwrite(f"shot_{n:03d}.jpg", frame)
            n += 1
        elif key == ord("f"):
            kind = kinds[(kinds.index(kind) + 1) % len(kinds)]
            filt = make_filter(kind, cfg)
        elif key == ord("h"):
            text = not text
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--source", help="ảnh hoặc thư mục ảnh (bỏ trống = webcam)")
    ap.add_argument("--out", default="pred_out")
    ap.add_argument("--cam", type=int, default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--fps", type=int, default=30, help="FPS yêu cầu camera")
    ap.add_argument("--no_mjpg", action="store_true", help="không ép định dạng MJPG (nếu camera không hỗ trợ)")
    ap.add_argument("--smooth", choices=["oneeuro", "ema", "none"], default=None)
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--mirror", action="store_true", help="chỉ lật hình HIỂN THỊ cho giống gương")
    ap.add_argument("--print", action="store_true", help="in toạ độ x,y,conf của 7 điểm mỗi khung")
    ap.add_argument("--print_hz", type=float, default=0.0, help="số lần in tọa độ mỗi giây khi dùng --print (mặc định 2)")
    a = ap.parse_args()
    est = HandPoseEstimator(a.ckpt)
    print(f"Thiết bị: {est.dev}; ảnh vào mạng {est.in_w}x{est.in_h}")
    run_images(est, a) if a.source else run_webcam(est, a)


if __name__ == "__main__":
    main()