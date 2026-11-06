"""So sánh các mô hình trên VIDEO / webcam: xuất video ghép cạnh nhau + bảng chỉ số (không cần nhãn).

    python compare_video.py --ckpt runs/exp1/best.pt --video clip.mp4 --out so_sanh.mp4
    python compare_video.py --ckpt runs/exp1/best.pt --video clip.mp4 --mediapipe
    python compare_video.py --ckpt runs/exp1/best.pt --cam 0 --max_frames 600

Chỉ số (video không có nhãn nên KHÔNG đo được sai số tuyệt đối, chỉ đo các tính chất quan sát được):
  tìm thấy tay   : % khung có kết quả (tay luôn có trong khung hình)
  tin cậy TB     : độ tin cậy trung bình
  ms / FPS       : thời gian xử lý mỗi khung của riêng mô hình đó (chưa gồm đọc video / vẽ)
  rung (jitter)  : dịch chuyển trung bình của 6 điểm giữa 2 khung liên tiếp, tính theo % độ dài bàn tay; thấp = ổn định
                   (chuyển động thật của tay làm tăng đều cho mọi mô hình nên vẫn so sánh được)
  lệch với bạn   : khoảng cách trung bình giữa mô hình mốc và mô hình của bạn (% độ dài bàn tay) - chỉ là mức bất đồng, chưa nói ai đúng;
                   hãy xem video để biết bên nào đúng
Mô hình của bạn và mốc đều dùng kết quả THÔ (không làm mượt) để công bằng.
"""
from __future__ import annotations

import argparse
import csv
import time

import sys
from pathlib import Path
sys.path.insert(0, str(next(p / "common" for p in Path(__file__).resolve().parents if (p / "common").is_dir())))

from pathlib import Path

from config import out_path

import cv2
import numpy as np

from baselines import Ours, add_baseline_args, build_baselines, draw_panel

SIX = [0, 1, 2, 3, 4, 6]


def run_video(methods, cap, writer_path=None, max_frames=0, skip=0, panel_h=540, show=False, log=None):
    """Chạy các mô hình trên từng khung. Trả về dict kết quả theo tên. `methods[0]` là mô hình của bạn."""
    names = [m.name for m in methods]
    rec = {n: dict(P=[], C=[], F=[], ms=[]) for n in names}
    writer, n_frame, idx = None, 0, -1
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 20.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if skip and idx % (skip + 1):
            continue
        panels = []
        for m in methods:
            t = time.perf_counter()
            pts, conf, found = m.predict(frame, None)
            ms = (time.perf_counter() - t) * 1000
            r = rec[m.name]
            r["P"].append(pts); r["C"].append(conf); r["F"].append(found); r["ms"].append(ms)
            if writer_path or show:
                panels.append(draw_panel(frame, pts, conf, found, m.name.split(" (")[0], ms))
        if panels:
            hh = panel_h
            ww = int(frame.shape[1] * hh / frame.shape[0])
            row = np.hstack([cv2.resize(p, (ww, hh)) for p in panels])
            if writer_path and writer is None:
                writer = cv2.VideoWriter(str(writer_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_src / (skip + 1),
                                         (row.shape[1], row.shape[0]))
            if writer is not None:
                writer.write(row)
            if show:
                cv2.imshow("So sanh (q de thoat)", row)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        n_frame += 1
        if n_frame % 50 == 0 and log:
            log(f"  {n_frame} khung...")
        if max_frames and n_frame >= max_frames:
            break
    if writer is not None:
        writer.release()
    for n in names:
        for k in rec[n]:
            rec[n][k] = np.array(rec[n][k])
    return rec


def video_stats(rec, names):
    ours = rec[names[0]]
    scale = np.linalg.norm(ours["P"][:, 5] - ours["P"][:, 6], axis=1)          # độ dài cổ tay -> tâm bàn tay (theo bạn)
    out = {}
    for n in names:
        r = rec[n]
        F = r["F"].astype(bool)
        both = F[1:] & F[:-1] & (scale[1:] > 8)
        step = np.linalg.norm(r["P"][1:, SIX] - r["P"][:-1, SIX], axis=2).mean(1)
        jit = step[both] / scale[1:][both] * 100 if both.any() else np.array([np.nan])
        d = {}
        if n != names[0]:
            m = F & ours["F"].astype(bool) & (scale > 8)
            dis = np.linalg.norm(r["P"][:, SIX] - ours["P"][:, SIX], axis=2).mean(1)
            d = dict(dis=float(np.mean(dis[m] / scale[m] * 100)) if m.any() else float("nan"),
                     lost=float((~F & ours["F"].astype(bool)).mean() * 100))
        out[n] = dict(found=float(F.mean() * 100), conf=float(r["C"][F][:, SIX].mean()) if F.any() else float("nan"),
                      ms=float(np.mean(r["ms"])), jit=float(np.nanmean(jit)), jit_med=float(np.nanmedian(jit)), **d)
    return out


def format_video_stats(st, names, n_frames):
    w = max(len(n) for n in names) + 2
    head = f"{'Mo hinh':{w}s}| tim thay | tin cay | ms/khung | FPS | rung TB | rung median | lech voi ban | mat tay (ban van thay)"
    L = [f"===== SO SANH TREN VIDEO ({n_frames} khung) =====", head, "-" * len(head)]
    for n in names:
        s = st[n]
        extra = f"   {s['dis']:6.1f}%   |   {s['lost']:5.1f}%" if "dis" in s else "      -       |      -"
        L.append(f"{n:{w}s}| {s['found']:6.1f}% | {s['conf']:6.2f}  | {s['ms']:7.1f}  | {1000 / s['ms']:4.0f} |"
                 f" {s['jit']:5.1f}%  |   {s['jit_med']:5.1f}%    |{extra}")
    L.append("Rung và lech tinh theo % do dai co tay->tam ban tay (thap hon = on dinh hon / it bat dong hon). Video khong co nhan nen can xem video de biet ben nao dung.")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--video", help="file video; bỏ trống = webcam")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--out", default=out_path("so_sanh.mp4"))
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0, help="bỏ qua bấy nhiêu khung giữa hai khung xử lý (tăng tốc)")
    ap.add_argument("--show", action="store_true", help="vừa chạy vừa hiện cửa sổ")
    add_baseline_args(ap)
    a = ap.parse_args()

    methods = [Ours(a.ckpt)] + build_baselines(a, static=False)
    names = [m.name for m in methods]
    if a.video:
        cap = cv2.VideoCapture(a.video)
    else:
        cap = cv2.VideoCapture(a.cam, cv2.CAP_DSHOW if __import__("os").name == "nt" else cv2.CAP_ANY)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if not cap.isOpened():
        raise SystemExit("Không mở được video/camera")
    print("Các mô hình:", names)
    rec = run_video(methods, cap, a.out, a.max_frames, a.skip, show=a.show, log=print)
    cap.release()
    n = len(rec[names[0]]["F"])
    if n < 2:
        raise SystemExit("Video quá ngắn")
    st = video_stats(rec, names)
    rep = format_video_stats(st, names, n)
    print("\n" + rep)
    base = Path(a.out).with_suffix("")
    Path(str(base) + "_report.txt").write_text(rep, encoding="utf-8")
    with open(str(base) + "_frames.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["frame"] + [f"{x}_{k}" for x in names for k in ("found", "conf", "ms")])
        for i in range(n):
            w.writerow([i] + [v for x in names for v in (int(rec[x]["F"][i]), f"{rec[x]['C'][i][SIX].mean():.3f}", f"{rec[x]['ms'][i]:.1f}")])
    print(f"\nĐã lưu: {a.out}, {base}_report.txt, {base}_frames.csv")


if __name__ == "__main__":
    main()