"""Đánh giá một mô hình đã huấn luyện: bảng sai số, đạt/chưa đạt, FPS, ảnh tốt/xấu nhất.

    python evaluate.py --run runs/exp1 --split test --bench
    python evaluate.py --run runs/exp1 --split val
    python evaluate.py --ckpt runs/exp1/best.pt --split train      # so với train để xem mức overfit

Kết quả: in ra màn hình + runs/exp1/report_<split>.txt, errors_<split>.csv, thư mục eval_<split>/ (ảnh)
"""
from __future__ import annotations

import argparse
import csv
import random
import time


import sys
from pathlib import Path
sys.path.insert(0, str(next(p / "common" for p in Path(__file__).resolve().parents if (p / "common").is_dir())))

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_pipeline import HandDataPipeline, KEYPOINT_NAMES
from dataset import HandTorchDataset
from estimator import HandPoseEstimator
from metrics import collect_predictions, format_report, summarize, swap_matrix
from model import load_checkpoint
from viz import draw_pred_vs_gt


def benchmark(ckpt: str, frame_bgr: np.ndarray, n: int = 100) -> tuple:
    """FPS đầu-cuối trên một khung hình thật: letterbox + mạng + giải mã (chưa gồm đọc camera và vẽ)."""
    est = HandPoseEstimator(ckpt)
    for _ in range(15):
        est.predict(frame_bgr)
    t = time.perf_counter()
    for _ in range(n):
        est.predict(frame_bgr)
    ms = (time.perf_counter() - t) / n * 1000
    return 1000.0 / ms, ms, str(est.dev)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="thư mục lần chạy, vd runs/exp1 (dùng best.pt trong đó)")
    ap.add_argument("--ckpt", help="hoặc chỉ định thẳng file checkpoint")
    ap.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    ap.add_argument("--bench", action="store_true", help="đo FPS")
    ap.add_argument("--n_img", type=int, default=12, help="số ảnh xấu nhất cần lưu (tốt nhất/ngẫu nhiên = một nửa)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--json", help="ghi đè đường dẫn JSON trong config")
    ap.add_argument("--images", help="ghi đè thư mục ảnh trong config")
    a = ap.parse_args()
    if not (a.run or a.ckpt):
        ap.error("cần --run hoặc --ckpt")

    ckpt = Path(a.ckpt) if a.ckpt else Path(a.run) / "best.pt"
    run_dir = ckpt.parent
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, ck = load_checkpoint(ckpt, dev)
    if a.json:
        cfg.json_path = a.json
    if a.images:
        cfg.img_dir = a.images
    print(f"Mô hình: {ckpt} (epoch {ck.get('epoch')}, {cfg.backbone}, ảnh {cfg.in_w}x{cfg.in_h})")

    pipe = HandDataPipeline.from_config(cfg)
    by_file = {r.file: r for r in pipe.records}
    sp_file = run_dir / "splits.json"
    if sp_file.exists():                                  # dùng đúng cách chia lúc huấn luyện
        import json
        splits = {k: [by_file[f] for f in v if f in by_file] for k, v in json.loads(sp_file.read_text()).items()}
    else:
        print("Không thấy splits.json, chia lại theo config trong checkpoint")
        splits = pipe.split(cfg.ratios, cfg.group_size, cfg.gap, cfg.split_seed)
    splits["all"] = pipe.records
    recs = splits[a.split]
    if not recs:
        raise SystemExit(f"Tập {a.split} rỗng")

    dl = DataLoader(HandTorchDataset(pipe, recs, False), batch_size=16, shuffle=False, num_workers=a.workers)
    pr = collect_predictions(model, dl, dev, cfg)

    fps = None
    if a.bench:
        fps, ms, devname = benchmark(str(ckpt), pipe.read_image(recs[0])[:, :, ::-1].copy())
        print(f"Tốc độ trên {devname}: {fps:.0f} FPS ({ms:.1f} ms/khung, letterbox + mạng + giải mã)")
    report = format_report(pr, cfg, f"{a.split.upper()} - {ckpt.name}", fps)
    print("\n" + report)
    (run_dir / f"report_{a.split}.txt").write_text(report, encoding="utf-8")

    # ------------------------------------------------------------------ từng ảnh
    sw, _ = swap_matrix(pr, cfg.swap_own_frac, cfg.swap_margin)
    err, rel, V = pr.err, pr.rel, pr.V
    mean_px = np.where(V.any(1), (err * V).sum(1) / V.sum(1).clip(1), 0.0)
    max_rel = np.where(V.any(1), (rel * V).max(1), 0.0)
    with open(run_dir / f"errors_{a.split}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "visibility", "camera", "mean_err_px", "max_err_vs_hand_size", "swapped_fingers"])
        for n in np.argsort(-mean_px):
            r = pr.recs[n]
            w.writerow([r.file, r.vis, r.cam, f"{mean_px[n]:.1f}", f"{max_rel[n]:.2f}",
                        ";".join(KEYPOINT_NAMES[i] for i in range(5) if sw[n, i])])

    out = run_dir / f"eval_{a.split}"
    out.mkdir(exist_ok=True)
    order = np.argsort(mean_px)
    k = a.n_img
    random.seed(0)
    picks = ([("worst", i) for i in order[::-1][:k]] + [("best", i) for i in order[:k // 2]] +
             [("rand", i) for i in random.sample(range(len(recs)), min(k // 2, len(recs)))])
    for rank, (tag, i) in enumerate(picks):
        r = pr.recs[i]
        img = draw_pred_vs_gt(pipe_read_bgr(pipe, r), pr.P[i], pr.G[i], pr.V[i], f"{tag} {r.file} {r.vis} {mean_px[i]:.0f}px")
        cv2.imwrite(str(out / f"{tag}_{rank:02d}_{r.file}"), img)
    print(f"\nĐã lưu: report_{a.split}.txt, errors_{a.split}.csv và {len(picks)} ảnh trong {out.resolve()}")


def pipe_read_bgr(pipe, rec):
    return cv2.cvtColor(pipe.read_image(rec), cv2.COLOR_RGB2BGR)


if __name__ == "__main__":
    main()