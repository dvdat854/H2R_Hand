"""Ghép 7 điểm bàn tay phải từ 2 camera thành toạ độ 3D (cm).  cam0 = camera BÊN TRÁI, cam1 = camera PHÍA TRÊN.

  # 1) Kiểm tra bằng NHÃN trong dữ liệu (không cần mô hình): độ lệch y giữa hai camera cho biết cách gán trục/hiệu chuẩn đúng chưa
  python test\\run_3d.py --source labels --frames 100-140 --plot
  python test\\run_3d.py --source labels --search_axes        # tự thử các cách gán trục/dấu, xếp theo độ khớp của y

  # 2) Dùng mô hình dự đoán trên cặp ảnh cam0_N / cam1_N trong dữ liệu
  python test\\run_3d.py --source model --ckpt D:\\...\\data\\runs\\exp1\\best.pt --frames 100-140 --plot

  # 3) Trực tiếp từ 2 webcam
  python test\\run_3d.py --source live --ckpt D:\\...\\data\\runs\\exp1\\best.pt --cam_side 0 --cam_top 1 --y_offset auto

  # 4) Trạng thái 5 ngón (gập/duỗi) + góc cổ tay: bước 1 lấy ngưỡng từ dữ liệu, bước 2 dùng ngưỡng
  python test\\run_3d.py --source model --ckpt ...\\best.pt --frames all --scale_top 0.0302 --scale_side 0.0317 --y_offset -0.40 --calib_thr
  python test\\run_3d.py --source model --ckpt ...\\best.pt --frames 100-140 --scale_top 0.0302 --scale_side 0.0317 --y_offset -0.40 --state
  (live: thêm --state; dùng file ngưỡng --thr_file, mặc định out_dir\\finger_thr.json)

  # 5) DUYỆT TỪNG CẶP ẢNH cam0/cam1 bằng NHÃN COCO (không chạy mô hình, không cần camera): kiểm chứng công thức, xoay góc nhìn 3D
  python test\\run_3d.py --browse --frames all --y_offset -0.40 --scale_top 0.0302 --scale_side 0.0317
  Phím: n / ] / . / PageDown = cặp sau;  b / [ / , / PageUp = cặp trước;  N, B (chữ hoa) = nhảy 10 cặp;  Home/End = đầu/cuối;
        Space = tự chạy;  ← → ↑ ↓ (A D W S), kéo chuột = xoay cửa sổ 3D;  + - = zoom;  R = đặt lại góc nhìn;  V = ẩn/hiện 3D;  q/ESC = thoát

Kết quả: CSV (frame, điểm, x, y, z, phần dư y, hợp lệ) trong thư mục out của config; --plot lưu PNG 3 hình chiếu.
Hệ trục: x sang TRÁI, y về TRƯỚC (dọc cẳng tay), z lên TRÊN, gốc = giao điểm hai trục quang học (đơn vị cm).
Các số CẦN HIỆU CHUẨN (mặc định chỉ là ước lượng): --hfov (góc nhìn ngang camera), --dist (khoảng cách 50 cm),
--top_axes/--side_axes (ảnh quay thế nào so với trục thế giới), --y_offset.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(next(p / "common" for p in Path(__file__).resolve().parents if (p / "common").is_dir())))

import argparse
import copy
import csv
import time

import cv2
import numpy as np

from config import Config, out_path
from data_pipeline import HandDataPipeline, KEYPOINT_NAMES, SKELETON
from viewer3d import Viewer3D
from hand_state import (FINGERS, FingerState, finger_dists, fit_thresholds, thumb_tip_dist, load_thresholds, save_thresholds, WristTracker)
from fusion3d import (CamModel, POINT_NAMES, estimate_y_offset, fuse, parse_axes, relative_to, search_axes)


def parse_frames(s):
    if s in (None, "", "all"):
        return None
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return set(out)


def build_cams(a, w, h):
    top = CamModel("top", parse_axes(a.top_axes), "z", a.dist_top or a.dist, +1, w, h, a.hfov_top or a.hfov, a.scale_top)
    side = CamModel("side", parse_axes(a.side_axes), "x", a.dist_side or a.dist, +1, w, h, a.hfov_side or a.hfov, a.scale_side)
    return top, side


def pairs_from_dataset(a, cfg):
    """{frame: (rec_side, rec_top)} cho các frame có đủ cả hai camera."""
    pipe = HandDataPipeline.from_config(cfg)
    by = {}
    for r in pipe.records:
        by.setdefault(r.frame, {})[r.cam] = r
    want = parse_frames(a.frames)
    out = {f: (d[a.side_cam], d[a.top_cam]) for f, d in sorted(by.items())
           if a.side_cam in d and a.top_cam in d and (want is None or f in want)}
    return pipe, out


def save_plot(path, xyz, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(bỏ qua --plot: pip install matplotlib)")
        return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    views = [(0, 1, "x (trái +)", "y (trước +)", "Nhìn từ trên (x-y)", True),
             (1, 2, "y (trước +)", "z (lên +)", "Nhìn từ bên (y-z)", False),
             (0, 2, "x (trái +)", "z (lên +)", "Nhìn từ trước (x-z)", True)]
    cols = ["#e63946", "#f4a261", "#e9c46a", "#2a9d8f", "#264653", "#6a4c93", "#1d3557"]
    for a_, (i, j, xl, yl, t, inv) in zip(ax, views):
        for p, q in SKELETON:
            a_.plot([xyz[p, i], xyz[q, i]], [xyz[p, j], xyz[q, j]], color="#999", lw=1)
        for k in range(7):
            a_.scatter(xyz[k, i], xyz[k, j], color=cols[k], s=60, zorder=3, label=POINT_NAMES[k])
        a_.set_xlabel(xl + " [cm]"); a_.set_ylabel(yl + " [cm]"); a_.set_title(t); a_.set_aspect("equal"); a_.grid(alpha=.3)
        if inv:
            a_.invert_xaxis()
    ax[0].legend(fontsize=7, ncol=2)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_rows(w, frame, res, xyz, conf=None):
    for k in range(7):
        w.writerow([frame, POINT_NAMES[k], f"{xyz[k, 0]:.2f}", f"{xyz[k, 1]:.2f}", f"{xyz[k, 2]:.2f}",
                    f"{res['res'][k]:.2f}", int(res["ok"][k]), "" if conf is None else f"{conf[k]:.2f}"])


def run_dataset(a, cfg):
    pipe, pairs = pairs_from_dataset(a, cfg)
    if not pairs:
        raise SystemExit("Không có cặp ảnh cam0/cam1 nào khớp --frames")
    r0 = next(iter(pairs.values()))[0]
    top, side = build_cams(a, r0.width, r0.height)
    est = None
    if a.source == "model":
        from estimator import HandPoseEstimator
        est = HandPoseEstimator(a.ckpt)
    P_side, P_top, C_side, C_top, frames = [], [], [], [], []
    for f, (rs, rt) in pairs.items():
        if est is None:
            P_side.append(rs.kp); P_top.append(rt.kp); C_side.append(np.ones(7)); C_top.append(np.ones(7))
        else:
            ps, cs = est.predict(cv2.cvtColor(pipe.read_image(rs), cv2.COLOR_RGB2BGR))
            pt, ct = est.predict(cv2.cvtColor(pipe.read_image(rt), cv2.COLOR_RGB2BGR))
            P_side.append(ps); P_top.append(pt); C_side.append(cs); C_top.append(ct)
        frames.append(f)
    P_side, P_top = np.array(P_side), np.array(P_top)
    C_side, C_top = np.array(C_side), np.array(C_top)
    print(f"{len(frames)} cặp ảnh ({a.source}), cam bên={a.side_cam}, cam trên={a.top_cam}")

    if a.calib_len:
        print(f"\nƯớc lượng tỉ lệ từ độ dài cổ tay -> đầu ngón giữa = {a.calib_len} cm (lấy khoảng cách pixel lớn nhất ~ p95, lúc tay duỗi trong mặt phẳng ảnh):")
        for name, P in (("top", P_top), ("side", P_side)):
            inside = ((P[:, [2, 6], 0] >= 0) & (P[:, [2, 6], 0] < r0.width) & (P[:, [2, 6], 1] >= 0) & (P[:, [2, 6], 1] < r0.height)).all(1)
            d = np.linalg.norm(P[:, 2] - P[:, 6], axis=1)[inside]
            if len(d) < 5:
                print(f"  camera {name}: không đủ khung có cổ tay và ngón giữa nằm trong ảnh ({len(d)})")
                continue
            px = float(np.percentile(d, 95))
            print(f"  camera {name}: ~{px:.0f} px  ->  --scale_{name} {a.calib_len / px:.4f}")
        print("Dùng hai giá trị --scale_top / --scale_side này (mỗi camera một giá trị riêng) rồi chạy lại. Tay hơi chúc/cuộn thì pixel ngắn hơn thật, nên số có thể hơi lớn.")
        return

    if a.search_axes:
        print("\nThử các cách gán trục (điểm càng nhỏ = y của hai camera càng khớp):")
        for score, ta, sa in search_axes(top, side, P_top.reshape(-1, 2), P_side.reshape(-1, 2)):
            fmt = lambda ax: ",".join(f"{n}{'+' if s > 0 else '-'}" for n, s in ax)
            print(f"  điểm {score:6.3f} cm   --top_axes {fmt(ta)}   --side_axes {fmt(sa)}")
        print("Lưu ý: đảo dấu y của CẢ HAI camera cho điểm như nhau; hướng +y thật sự (về trước) và dấu của x, z phải kiểm tra bằng cách di chuyển tay.")
        return

    y_off = a.y_offset
    if y_off == "auto":
        y_off = estimate_y_offset(top, side, P_top.reshape(-1, 2), P_side.reshape(-1, 2))
        print(f"Độ lệch gốc y tự ước lượng: {y_off:.2f} cm  (dùng --y_offset {y_off:.2f} cho các lần sau)")
    y_off = float(y_off)

    path = Path(a.out) if a.out else Path(out_path("pose3d.csv"))
    thr_path = Path(a.thr_file) if a.thr_file else Path(out_path("finger_thr.json"))
    if a.calib_thr:
        D, V, TP, TV = [], [], [], []
        for i in range(len(frames)):
            r = fuse(top, side, P_top[i], P_side[i], C_top[i], C_side[i], y_off, a.thr)
            D.append(finger_dists(r["xyz"])); V.append(r["ok"][:5] & r["ok"][5])
            TP.append(float(thumb_tip_dist(r["xyz"]))); TV.append(bool(r["ok"][0] and r["ok"][1:4].all()))
        th = fit_thresholds(np.array(D), np.array(V), tip=np.array(TP), tip_valid=np.array(TV))
        if "thumb_tip" in th:
            t_ = th["thumb_tip"]
            print(f"  ngón cái (khoảng cách tới đầu ngón gần nhất): T = {t_['thr']:.2f} cm (gập ~{t_['gap_mean']:.1f}, duỗi ~{t_['duoi_mean']:.1f}, độ tách {t_['do_tach']:.1f}, n={t_['n']})  <- dùng cái này cho ngón cái")
        print(f"\nNgưỡng gập/duỗi từ {len(frames)} khung (tách 2 cụm Otsu trên khoảng cách đầu ngón -> lòng bàn tay):")
        for n in FINGERS:
            if n not in th["thr"]:
                print(f"  {n}: không đủ dữ liệu"); continue
            i = th["info"][n]
            warn = "" if i["do_tach"] >= 3 else "   <-- hai cụm chưa tách rõ: thiếu khung gập hoặc duỗi, hoặc ngón này đo kém"
            print(f"  {n:6s} T = {th['thr'][n]:5.2f} cm  (gập ~{i['gap_mean']:.1f}, duỗi ~{i['duoi_mean']:.1f}, độ tách {i['do_tach']:.1f}, n={i['n']}){warn}")
        save_thresholds(thr_path, th)
        print("Đã lưu:", thr_path.resolve(), "(chạy lại với --state)")
        return
    fs = None
    if a.state:
        if not thr_path.exists():
            raise SystemExit(f"Chưa có file ngưỡng {thr_path}. Chạy trước với --calib_thr (nên --frames all).")
        fs = FingerState(load_thresholds(thr_path))
        wt = WristTracker(alpha=1.0 if a.ang_alpha is None else a.ang_alpha)
        st_fh = open(path.with_name("state3d.csv"), "w", newline="", encoding="utf-8-sig")
        st_w = csv.writer(st_fh)
        st_w.writerow(["frame"] + [f"d_{n}_cm" for n in FINGERS] + [f"s_{n}" for n in FINGERS] + ["yaw_deg", "pitch_deg", "roll_deg", "roll_valid"])
    res_all = []
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "point", "x_cm", "y_cm", "z_cm", "y_residual_cm", "ok", "conf"])
        for i, f in enumerate(frames):
            r = fuse(top, side, P_top[i], P_side[i], C_top[i], C_side[i], y_off, a.thr)
            xyz = relative_to(r["xyz"], a.relative)
            write_rows(w, f, r, xyz, np.minimum(C_top[i], C_side[i]))
            res_all.append(r["res"])
            if fs is not None:
                s_ = fs.update(r["xyz"], r["ok"]); wa = wt.update(r["xyz"], r["ok"]); d_ = finger_dists(r["xyz"])
                st_w.writerow([f] + [f"{v:.2f}" for v in d_] + [int(v) for v in s_] + [f"{wa[k]:.1f}" for k in ("yaw", "pitch", "roll")] + [int(wa["roll_valid"])])
            if a.plot and i == 0:
                save_plot(path.with_name(f"pose3d_frame{f}.png"), xyz, f"Frame {f}  ({a.source})")
    if fs is not None:
        st_fh.close()
        print("Đã ghi trạng thái ngón + góc cổ tay:", path.with_name("state3d.csv").resolve())
    res_all = np.abs(np.array(res_all))
    print(f"\nPhần dư |y_trên - y_bên|: trung vị {np.median(res_all):.2f} cm, p90 {np.percentile(res_all, 90):.2f} cm, "
          f"hợp lệ (<= {a.thr} cm) {np.mean(res_all <= a.thr) * 100:.1f}%")
    print("Phần dư nhỏ = hai camera và cách gán trục khớp nhau. Phần dư lớn: kiểm tra --top_axes/--side_axes, --hfov, --y_offset.")
    print("Đã ghi:", path.resolve())


def draw(frame, pts, label, xyz=None, ok=None):
    img = frame.copy()
    for i, j in SKELETON:
        cv2.line(img, tuple(map(int, pts[i])), tuple(map(int, pts[j])), (255, 255, 255), 2, cv2.LINE_AA)
    for k in range(7):
        cv2.circle(img, tuple(map(int, pts[k])), 7, (0, 255, 0) if ok is None or ok[k] else (0, 0, 255), -1, cv2.LINE_AA)
    cv2.putText(img, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
    if xyz is not None:
        for k, name in ((6, "wrist"), (5, "palm"), (0, "thumb"), (1, "index"), (2, "middle"), (3, "ring"), (4, "pinky")):
            cv2.putText(img, f"{name:6s} {xyz[k, 0]:6.1f} {xyz[k, 1]:6.1f} {xyz[k, 2]:6.1f}", (10, 56 + 24 * [6, 5, 0, 1, 2, 3, 4].index(k)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 0), 1, cv2.LINE_AA)
    return img


def run_live(a, cfg):
    from estimator import HandPoseEstimator
    est = HandPoseEstimator(a.ckpt)

    def open_cam(idx):
        import os
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        if not cap.isOpened():
            raise SystemExit(f"Không mở được camera {idx}")
        return cap
    cs_, ct_ = open_cam(a.cam_side), open_cam(a.cam_top)
    top = side = None
    y_off = None if a.y_offset == "auto" else float(a.y_offset)
    calib = []
    path = Path(a.out) if a.out else Path(out_path("pose3d_live.csv"))
    fh = open(path, "w", newline="", encoding="utf-8-sig")
    w = csv.writer(fh)
    w.writerow(["time_s", "point", "x_cm", "y_cm", "z_cm", "y_residual_cm", "ok", "conf"])
    fstate = None
    if a.state:
        tp = Path(a.thr_file) if a.thr_file else Path(out_path("finger_thr.json"))
        if not tp.exists():
            raise SystemExit(f"Chưa có file ngưỡng {tp}. Chạy trước với --source model --frames all --calib_thr")
        fstate = FingerState(load_thresholds(tp))
        wtrack = WristTracker(alpha=0.5 if a.ang_alpha is None else a.ang_alpha)
    viewer = Viewer3D() if a.view3d else None
    t0, last = time.perf_counter(), 0.0
    print("Nhấn q/ESC để thoát. " + ("Cửa sổ 3D: ← → ↑ ↓ (hoặc A D W S) xoay, +/- phóng to thu nhỏ, R đặt lại, V ẩn/hiện, kéo chuột để xoay. " if viewer else "")
          + "" + ("Đang ước lượng độ lệch y trong 30 khung đầu (đặt tay yên trong tầm nhìn)..." if y_off is None else ""))
    while True:
        ok1, fs = cs_.read(); ok2, ft = ct_.read()
        if not (ok1 and ok2):
            break
        if top is None:
            top, side = build_cams(a, ft.shape[1], ft.shape[0])
            side.width, side.height = fs.shape[1], fs.shape[0]
        ps, cs = est.predict(fs); pt, ct = est.predict(ft)
        if y_off is None:
            calib.append(estimate_y_offset(top, side, pt, ps))
            if len(calib) >= 30:
                y_off = float(np.median(calib)); print(f"Độ lệch gốc y: {y_off:.2f} cm")
            xyz = None; r = None; state = None; wa = None
        else:
            r = fuse(top, side, pt, ps, ct, cs, y_off, a.thr)
            xyz = relative_to(r["xyz"], a.relative)
            state = fstate.update(r["xyz"], r["ok"]) if fstate is not None else None
            wa = wtrack.update(r["xyz"], r["ok"]) if fstate is not None else None     # cập nhật MỌI khung (không phụ thuộc --print_hz)
            t = time.perf_counter() - t0
            write_rows(w, f"{t:.3f}", r, xyz, np.minimum(ct, cs))
            if a.print_hz <= 0 or t - last >= 1.0 / a.print_hz:
                last = t
                msg = " | ".join(f"{POINT_NAMES[k][:2]} {xyz[k, 0]:.1f},{xyz[k, 1]:.1f},{xyz[k, 2]:.1f}" for k in range(7))
                if fstate is not None:
                    msg = f"ngón {''.join(map(str, state))} | yaw {wa['yaw']:.0f} pitch {wa['pitch']:.0f} roll {wa['roll']:.0f}{'' if wa['roll_valid'] else '*'} | " + msg
                print(msg, flush=True)
        both = np.hstack([cv2.resize(draw(fs, ps, "cam ben (trai)", xyz, None if r is None else r["ok"]), (640, 360)),
                          cv2.resize(draw(ft, pt, "cam tren", None, None if r is None else r["ok"]), (640, 360))])
        cv2.imshow("3D (q de thoat)", both)
        if viewer is not None:
            viewer.show(xyz, None if r is None else r["ok"], state, wa)
        k = cv2.waitKeyEx(1)
        if viewer is not None and viewer.handle_key(k):
            continue
        if 0 <= k < 256 and k in (ord("q"), 27):
            break
    fh.close(); cs_.release(); ct_.release(); cv2.destroyAllWindows()
    print("Đã ghi:", path.resolve())


# ----------------------------------------------------------------------------------------------- duyệt cặp ảnh bằng nhãn COCO
KEYS_NEXT = {ord("n"), ord("]"), ord("."), 2228224, 65366}       # n ] . PageDown
KEYS_PREV = {ord("b"), ord("["), ord(","), 2162688, 65365}       # b [ , PageUp
KEYS_HOME, KEYS_END = {2359296, 65360}, {2293760, 65367}


def browse_dataset(a, cfg, sink):
    """Duyệt từng cặp ảnh (cam bên / cam trên) trong dữ liệu bằng NHÃN COCO có sẵn: không chạy mô hình, không mở camera.
    Với mỗi cặp: ghép 3D (fuse) -> trạng thái ngón (FingerState) + góc cổ tay (WristTracker), rồi giao cho `sink` hiển thị.
    sink.show(item) vẽ cửa sổ 3D/robot; sink.handle_key(k) -> True nếu phím thuộc về cửa sổ đó (xoay, zoom...); sink.on_change(item) tuỳ chọn.
    Mỗi cặp được tính ĐỘC LẬP (không nhớ trạng thái khung trước) nên cùng một cặp luôn cho cùng một kết quả dù đi tới hay lùi."""
    pipe, pairs = pairs_from_dataset(a, cfg)
    if not pairs:
        raise SystemExit("Không có cặp ảnh cam0/cam1 nào khớp --frames")
    frames = list(pairs)
    n = len(frames)
    P_side = np.array([pairs[f][0].kp for f in frames], float)
    P_top = np.array([pairs[f][1].kp for f in frames], float)
    r0 = pairs[frames[0]][0]
    top, side = build_cams(a, r0.width, r0.height)
    ones = np.ones(7)
    y_off = a.y_offset
    if y_off == "auto":
        y_off = estimate_y_offset(top, side, P_top.reshape(-1, 2), P_side.reshape(-1, 2))
        print(f"Độ lệch gốc y tự ước lượng: {y_off:.2f} cm  (dùng --y_offset {y_off:.2f} cho các lần sau)")
    y_off = float(y_off)

    tp = Path(a.thr_file) if a.thr_file else Path(out_path("finger_thr.json"))
    if tp.exists():
        th = load_thresholds(tp)
        print("Ngưỡng ngón tay:", tp.resolve())
    else:
        import copy
        a_all = copy.copy(a); a_all.frames = "all"                       # ngưỡng tính trên TOÀN BỘ dữ liệu, không chỉ đoạn --frames đang xem
        _, pa = pairs_from_dataset(a_all, cfg)
        Ps = np.array([v[0].kp for v in pa.values()], float); Pt = np.array([v[1].kp for v in pa.values()], float)
        D, V, TP, TV = [], [], [], []
        for j in range(len(Ps)):
            r = fuse(top, side, Pt[j], Ps[j], ones, ones, y_off, a.thr)
            D.append(finger_dists(r["xyz"])); V.append(r["ok"][:5] & r["ok"][5])
            TP.append(float(thumb_tip_dist(r["xyz"]))); TV.append(bool(r["ok"][0] and r["ok"][1:4].all()))
        th = fit_thresholds(np.array(D), np.array(V), tip=np.array(TP), tip_valid=np.array(TV))
        print(f"Chưa có {tp.name}: tự tính ngưỡng ngón tay từ nhãn của {len(Ps)} cặp ảnh (chạy --calib_thr để lưu file).")
    for nm, v in (("thumb", 8.0), ("index", 8.9), ("middle", 8.3), ("ring", 7.8), ("pinky", 7.3)):      # ngón nào thiếu dữ liệu: ngưỡng mặc định
        if nm not in th["thr"]:
            th["thr"][nm] = v; th.setdefault("margin", {})[nm] = 0.3
            print(f"  (ngón {nm}: không đủ dữ liệu, dùng ngưỡng mặc định {v} cm)")

    def compute(i):
        f = frames[i]
        rs, rt = pairs[f]
        r = fuse(top, side, P_top[i], P_side[i], ones, ones, y_off, a.thr)
        fingers = FingerState(th).update(r["xyz"], r["ok"])
        ang = WristTracker(alpha=1.0).update(r["xyz"], r["ok"])
        return {"i": i, "n": n, "frame": f, "xyz": r["xyz"], "ok": r["ok"], "res": r["res"], "fingers": fingers, "ang": ang,
                "P_side": P_side[i], "P_top": P_top[i], "rec_side": rs, "rec_top": rt,
                "img_side": cv2.cvtColor(pipe.read_image(rs), cv2.COLOR_RGB2BGR), "img_top": cv2.cvtColor(pipe.read_image(rt), cv2.COLOR_RGB2BGR)}

    def cams_image(it):
        ok = it["ok"]
        both = np.hstack([cv2.resize(draw(it["img_side"], it["P_side"], f"{a.side_cam} ben (trai)", None, ok), (640, 360)),
                          cv2.resize(draw(it["img_top"], it["P_top"], f"{a.top_cam} tren", None, ok), (640, 360))])
        strip = np.full((64, 1280, 3), 30, np.uint8)
        res = np.abs(it["res"])
        ang = it["ang"]
        lines = [f"frame {it['frame']}  ({it['i'] + 1}/{it['n']})   vis: {it['rec_side'].vis} / {it['rec_top'].vis}   "
                 f"|y_tren - y_ben| trung vi {np.median(res):.2f} cm, lon nhat {res.max():.2f} cm, khop {int(it['ok'].sum())}/7",
                 "n/b: cap sau/truoc   N/B: nhay 10   Home/End   Space: tu chay   xoay 3D: mui ten hoac A D W S, keo chuot   q: thoat"]
        for j, t in enumerate(lines):
            cv2.putText(strip, t, (10, 22 + 26 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200) if j else (0, 220, 255), 1, cv2.LINE_AA)
        return np.vstack([both, strip])

    def report(it):
        x, ang = it["xyz"], it["ang"]
        print(f"frame {it['frame']} ({it['i'] + 1}/{it['n']}) | ngón {''.join(map(str, it['fingers']))} | yaw {ang['yaw']:.0f} pitch {ang['pitch']:.0f} "
              f"roll {ang['roll']:.0f}{'' if ang['roll_valid'] else '*'} | " + " | ".join(f"{POINT_NAMES[k][:2]} {x[k, 0]:.1f},{x[k, 1]:.1f},{x[k, 2]:.1f}" for k in range(7))
              + f" | res med {np.median(np.abs(it['res'])):.2f}", flush=True)

    i, shown, playing, last = 0, -1, False, time.perf_counter()
    print(f"{n} cặp ảnh. n/b: cặp sau/trước, N/B: nhảy 10, Home/End, Space: tự chạy, q/ESC: thoát.")
    it = None
    while True:
        if shown != i:
            it = compute(i); shown = i
            report(it)
            if hasattr(sink, "on_change"):
                sink.on_change(it)
        cv2.imshow("2 camera - nhan COCO", cams_image(it))
        sink.show(it)
        k = cv2.waitKeyEx(30)
        if sink.handle_key(k):
            continue
        if playing and time.perf_counter() - last >= 1.0 / max(a.fps, 0.1):
            last = time.perf_counter(); i = (i + 1) % n
        if k in KEYS_NEXT:
            i = (i + 1) % n
        elif k in KEYS_PREV:
            i = (i - 1) % n
        elif k in (ord("N"),):
            i = min(i + 10, n - 1)
        elif k in (ord("B"),):
            i = max(i - 10, 0)
        elif k in KEYS_HOME:
            i = 0
        elif k in KEYS_END:
            i = n - 1
        elif k == ord(" "):
            playing = not playing; last = time.perf_counter()
        elif 0 <= k < 256 and k in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


class _Sink3D:
    """Cửa sổ 3D skeleton cho browse_dataset."""
    def __init__(self):
        self.v = Viewer3D()

    def show(self, it):
        self.v.show(it["xyz"], it["ok"], it["fingers"], it["ang"])

    def handle_key(self, k):
        return self.v.handle_key(k)


def run_browse(a, cfg):
    browse_dataset(a, cfg, _Sink3D())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["labels", "model", "live"], default="labels")
    ap.add_argument("--ckpt", help="best.pt (cho model/live)")
    ap.add_argument("--frames", default="all", help="vd 100-140 hoặc 5,9,12 hoặc all")
    ap.add_argument("--side_cam", default="cam0", help="tên camera BÊN trong dữ liệu (tiền tố tên file)")
    ap.add_argument("--top_cam", default="cam1", help="tên camera TRÊN trong dữ liệu")
    ap.add_argument("--cam_side", type=int, default=0, help="chỉ số webcam bên (live)")
    ap.add_argument("--cam_top", type=int, default=1, help="chỉ số webcam trên (live)")
    ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=720)
    g = ap.add_argument_group("hình học camera (cần hiệu chuẩn)")
    g.add_argument("--dist", type=float, default=50.0, help="khoảng cách camera -> gốc (cm)")
    g.add_argument("--dist_top", type=float, default=None); g.add_argument("--dist_side", type=float, default=None)
    g.add_argument("--hfov", type=float, default=70.0, help="góc nhìn ngang của camera (độ); webcam thường 60-90")
    g.add_argument("--hfov_top", type=float, default=None); g.add_argument("--hfov_side", type=float, default=None)
    g.add_argument("--scale_top", type=float, default=None, help="cm/pixel (trực giao) - ghi đè hfov và phối cảnh")
    g.add_argument("--scale_side", type=float, default=None)
    g.add_argument("--top_axes", default="x-,y-", help="pixel u (sang phải), v (xuống) của camera trên ứng với trục nào")
    g.add_argument("--side_axes", default="z-,y+", help="tương tự cho camera bên")
    g.add_argument("--y_offset", default="0", help="cm, hoặc 'auto' để tự ước lượng")
    ap.add_argument("--thr", type=float, default=3.0, help="phần dư y tối đa (cm) để coi điểm là khớp giữa hai camera")
    ap.add_argument("--relative", choices=["none", "wrist", "palm"], default="none", help="xuất toạ độ tương đối so với điểm này")
    ap.add_argument("--search_axes", action="store_true")
    ap.add_argument("--calib_len", type=float, default=None,
                    help="độ dài thật (cm) từ cổ tay tới đầu ngón giữa khi tay duỗi: in ra --scale_top/--scale_side gợi ý rồi thoát")
    ap.add_argument("--calib_thr", action="store_true", help="tính ngưỡng gập/duỗi từng ngón từ dữ liệu (nên --frames all), lưu finger_thr.json rồi thoát")
    ap.add_argument("--state", action="store_true", help="xuất trạng thái 5 ngón (1 = gập) + góc cổ tay (yaw/pitch/roll)")
    ap.add_argument("--thr_file", default=None, help="file ngưỡng ngón (mặc định out_dir\\finger_thr.json)")
    ap.add_argument("--ang_alpha", type=float, default=None, help="làm mượt góc cổ tay (0-1; 1 = không mượt). Mặc định: live 0.5, dữ liệu 1.0")
    ap.add_argument("--view3d", action="store_true", help="live: mở thêm cửa sổ 3D (skeleton 7 điểm), xoay bằng ← → ↑ ↓ hoặc A D W S hoặc kéo chuột")
    ap.add_argument("--browse", action="store_true", help="duyệt từng cặp ảnh cam0/cam1 trong dữ liệu bằng NHÃN COCO + cửa sổ 3D (không cần mô hình/camera)")
    ap.add_argument("--fps", type=float, default=5.0, help="browse: tốc độ tự chạy (cặp/giây) khi nhấn Space")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--print_hz", type=float, default=0.0, help="live: số lần in/giây (0 = mọi khung)")
    ap.add_argument("--out", default=None, help="file CSV (mặc định trong out_dir của config)")
    a = ap.parse_args()
    if a.source in ("model", "live") and not a.ckpt:
        ap.error("--ckpt là bắt buộc với --source model/live")
    cfg = Config()
    if a.browse:
        if a.source != "labels":
            ap.error("--browse chỉ dùng nhãn COCO: bỏ --source hoặc dùng --source labels")
        return run_browse(a, cfg)
    run_live(a, cfg) if a.source == "live" else run_dataset(a, cfg)


if __name__ == "__main__":
    main()