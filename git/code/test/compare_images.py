"""So sánh mô hình tự đào tạo với mô hình có sẵn (OpenCV OpenPose, tuỳ chọn MediaPipe) trên ảnh TEST trong dữ liệu.

    python compare_images.py --run runs/exp1 --split test
    python compare_images.py --run runs/exp1 --op_crop both --mediapipe        # thêm oracle crop và MediaPipe
    python compare_images.py --run runs/exp1 --n_img 30

Đầu ra trong runs/exp1/compare_test/ : report.txt, per_image.csv, summary.png, ảnh ghép side_by_side/*.jpg
Ảnh ghép gồm ảnh ngẫu nhiên VÀ những ảnh mà mô hình mốc thắng bạn (để báo cáo trung thực).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(next(p / "common" for p in Path(__file__).resolve().parents if (p / "common").is_dir())))

from baselines import Ours, add_baseline_args, build_baselines, time_predictor
from compare_core import (make_preds, per_image_px, run_method, stats, table_by_point, table_by_vis, table_main)
from data_pipeline import HandDataPipeline
from metrics import accept_mask
from viz import draw_pred_vs_gt

FOOT = """
Cách đọc công bằng:
 - Mô hình của bạn được đào tạo trên đúng loại dữ liệu/camera này (lợi thế "sân nhà"); các mô hình mốc là mô hình tổng quát,
   không được đào tạo trên dữ liệu của bạn. Kết quả trên TẬP TEST (mô hình chưa thấy) cho thấy bạn thắng nhờ dữ liệu chuyên biệt.
 - Chỉ số chính dùng 6 điểm (5 đầu ngón + cổ tay) vì "palm" mỗi nơi định nghĩa một kiểu.
 - Tốc độ: mô hình của bạn chạy trên GPU, mốc chạy trên CPU (cách chúng được dùng thực tế); đây là so sánh triển khai thực tế, không phải so thuật toán.
 - 'OpenPose (oracle crop)' được cắt sẵn quanh tay bằng NHÃN - điều không có khi chạy thật - nên là mốc tốt nhất có thể của nó.
"""


def panel(bgr, P, G, V, found, title, px):
    if found:
        img = draw_pred_vs_gt(bgr, P, G, V, f"{title} {px:.0f}px")
    else:
        img = bgr.copy()
        for g in G:
            cv2.circle(img, tuple(map(int, g)), 8, (0, 200, 0), -1)
        cv2.putText(img, f"{title}: KHONG TIM THAY TAY", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
    return cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)


def chart(path, names, rows, ms):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(bỏ qua biểu đồ: pip install matplotlib)")
        return
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    data = [("Sai so TB (px) - thap hon tot", [rows[n]["px_det"] for n in names]),
            ("PCK@10% - cao hon tot", [rows[n]["pck10"] for n in names]),
            ("% anh nham ngon - thap hon tot", [rows[n]["swap_img"] * 100 for n in names]),
            ("FPS - cao hon tot", [1000 / ms[n] for n in names])]
    cols = ["#2a9d8f"] + ["#8d99ae", "#e76f51", "#e9c46a", "#6d597a"][: len(names) - 1]
    for a, (t, v) in zip(ax, data):
        a.bar(range(len(names)), v, color=cols[: len(names)])
        a.set_title(t, fontsize=10)
        a.set_xticks(range(len(names)))
        a.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=7)
        for i, x in enumerate(v):
            a.text(i, x, f"{x:.2f}" if x < 10 else f"{x:.0f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run")
    ap.add_argument("--ckpt")
    ap.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    ap.add_argument("--json")
    ap.add_argument("--images")
    ap.add_argument("--n_img", type=int, default=12, help="số ảnh ngẫu nhiên để ghép (thêm 1/2 số đó ảnh mốc thắng)")
    ap.add_argument("--limit", type=int, default=0, help=">0: chỉ lấy ngần ấy ảnh đầu (chạy thử nhanh)")
    add_baseline_args(ap)
    a = ap.parse_args()
    if not (a.run or a.ckpt):
        ap.error("cần --run hoặc --ckpt")
    ckpt = Path(a.ckpt) if a.ckpt else Path(a.run) / "best.pt"

    ours = Ours(str(ckpt))
    cfg = ours.cfg
    if a.json:
        cfg.json_path = a.json
    if a.images:
        cfg.img_dir = a.images
    pipe = HandDataPipeline.from_config(cfg)
    by_file = {r.file: r for r in pipe.records}
    sp = ckpt.parent / "splits.json"
    if sp.exists():
        splits = {k: [by_file[f] for f in v if f in by_file] for k, v in json.loads(sp.read_text()).items()}
    else:
        splits = pipe.split(cfg.ratios, cfg.group_size, cfg.gap, cfg.split_seed)
    splits["all"] = pipe.records
    recs = splits[a.split][: a.limit or None]
    if not recs:
        raise SystemExit("Tập ảnh rỗng")
    read_bgr = lambda r: cv2.cvtColor(pipe.read_image(r), cv2.COLOR_RGB2BGR)
    methods = [ours] + build_baselines(a, static=True)
    names = [m.name for m in methods]
    print(f"So sánh {len(methods)} mô hình trên {len(recs)} ảnh {a.split}: {names}")

    outs = {m.name: run_method(m, recs, read_bgr, use_box=True) for m in methods}
    founds = {n: o["found"] for n, o in outs.items()}
    prs = {n: make_preds(recs, o, fair=True) for n, o in outs.items()}
    prs_all = {n: make_preds(recs, o, fair=False) for n, o in outs.items()}

    f0 = read_bgr(recs[0])
    box0 = None
    from baselines import gt_box
    box0 = gt_box(recs[0].kp, recs[0].width, recs[0].height)
    ms = {m.name: time_predictor(m, f0, box0, n=60 if m.device.startswith("cuda") else 20) for m in methods}

    rows = {n: stats(prs[n], founds[n], cfg) for n in names}
    info = ["Kích thước / thông số:"] + [
        f"  {m.name}: {('%.1fM tham số' % (m.n_params / 1e6)) if m.n_params else 'n/a'}, "
        f"{('%.0f MB file' % m.size_mb) if m.size_mb else 'n/a'}, chạy trên {m.device}" for m in methods]
    rep = "\n\n".join([f"===== SO SÁNH TRÊN TẬP {a.split.upper()} ({len(recs)} ảnh; chỉ số tính trên ảnh không phải invisible) =====",
                       table_main(names, prs, founds, cfg, ms), table_by_vis(names, prs, founds, cfg),
                       table_by_point(names, prs_all, founds, cfg), "\n".join(info), FOOT])
    print("\n" + rep)

    out = (ckpt.parent / f"compare_{a.split}")
    (out / "side_by_side").mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(rep, encoding="utf-8")
    px = {n: per_image_px(prs[n], founds[n]) for n in names}
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "visibility"] + [f"{n}_px" for n in names] + [f"{n}_found" for n in names])
        for i, r in enumerate(recs):
            w.writerow([r.file, r.vis] + [f"{px[n][i]:.1f}" for n in names] + [int(founds[n][i]) for n in names])
    chart(out / "summary.png", names, rows, ms)

    ok = np.where(accept_mask(prs[names[0]], cfg))[0]
    random.seed(0)
    picks = [("rand", i) for i in random.sample(list(ok), min(a.n_img, len(ok)))]
    if len(names) > 1:
        base = np.nanmin(np.stack([np.where(np.isnan(px[n]), np.inf, px[n]) for n in names[1:]]), axis=0)
        gap = base - np.where(np.isnan(px[names[0]]), np.inf, px[names[0]])      # <0: mốc tốt hơn bạn
        worst = [i for i in np.argsort(gap) if i in set(ok) and np.isfinite(gap[i])][: a.n_img // 2]
        picks += [("baseline_thang", i) for i in worst]
    for rank, (tag, i) in enumerate(picks):
        r = recs[i]
        bgr = read_bgr(r)
        ps = [panel(bgr, prs_all[n].P[i], prs_all[n].G[i], prs_all[n].V[i], founds[n][i], n.split(" (")[0][:18], px[n][i])
              for n in names]
        cv2.imwrite(str(out / "side_by_side" / f"{tag}_{rank:02d}_{r.file}"), np.hstack(ps), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"\nĐã lưu vào {out.resolve()}: report.txt, per_image.csv, summary.png, side_by_side/ ({len(picks)} ảnh ghép)")


if __name__ == "__main__":
    main()