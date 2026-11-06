"""Huấn luyện mô hình keypoint bàn tay.

    python train.py --name exp1                          # dùng cấu hình mặc định trong config.py
    python train.py --name exp2 --set epochs=80 backbone=resnet18 aug.p_rot_full=0.3
    python train.py --name thu --set debug_n=64 epochs=2 workers=0     # chạy thử vài chục giây để kiểm tra không lỗi
    python train.py --name exp1 --resume                 # tiếp tục từ runs/exp1/last.pt sau khi bị dừng

Kết quả trong runs/<name>/ : config.json, splits.json, log.csv, best.pt, last.pt, results.json
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
import warnings
from pathlib import Path
from export_deploy import export_run
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(next(p / "common" for p in Path(__file__).resolve().parents if (p / "common").is_dir())))

from config import Config
from data_pipeline import HandDataPipeline
from dataset import limit_records, make_loaders
from losses import heatmap_loss
from metrics import collect_predictions, format_summary, summarize
from model import build_model, load_checkpoint, load_raw, save_checkpoint
from utils import set_seed


class EMA:
    """Trung bình trượt của trọng số: mô hình dùng để đánh giá/lưu thường ổn định hơn trọng số đang huấn luyện."""

    def __init__(self, model, decay: float):
        self.m = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step: int):
        d = min(self.decay, (1 + step) / (10 + step))           # đầu quá trình EMA bám sát hơn
        for e, p in zip(self.m.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(p.detach(), alpha=1 - d)
            else:
                e.copy_(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="tên lần chạy -> thư mục runs/<name>")
    ap.add_argument("--set", nargs="*", default=[], help="ghi đè cấu hình, vd epochs=80 aug.p_flip=0")
    ap.add_argument("--resume", action="store_true", help="tiếp tục từ last.pt")
    a = ap.parse_args(argv)

    cfg = Config()
    if a.name:
        cfg.name = a.name
    run_dir = cfg.run_dir
    if a.resume and (run_dir / "config.json").exists():
        cfg = Config.load(run_dir / "config.json")             # giữ đúng cấu hình của lần chạy cũ
    cfg.apply_overrides(a.set)
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.json")

    set_seed(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    use_amp = bool(cfg.amp and dev.type == "cuda")
    print(f"Thiết bị: {dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else ''}   thư mục: {run_dir.resolve()}")

    # ------------------------------------------------------------------ dữ liệu
    pipe = HandDataPipeline.from_config(cfg)
    miss = pipe.missing_images()
    if miss:
        raise SystemExit(f"Thiếu {len(miss)} ảnh trong {cfg.img_dir} (vd {miss[:3]}). Kiểm tra lại img_dir trong config.py.")
    splits = pipe.split(cfg.ratios, cfg.group_size, cfg.gap, cfg.split_seed)
    if cfg.debug_n:
        splits = limit_records(splits, cfg.debug_n, cfg.seed)
        print(f"[debug_n={cfg.debug_n}] chỉ dùng một phần nhỏ dữ liệu để chạy thử")
    print(pipe.summary(splits))
    (run_dir / "splits.json").write_text(
        json.dumps({k: [r.file for r in v] for k, v in splits.items()}, indent=0), encoding="utf-8")
    dl_tr, dl_va, dl_te = make_loaders(cfg, pipe, splits)

    # ------------------------------------------------------------------ mô hình
    model = build_model(cfg).to(dev)
    ema = EMA(model, cfg.ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.epochs * steps_per_epoch, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=use_amp)
    print(f"Mô hình {cfg.backbone}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M tham số, "
          f"{steps_per_epoch} bước/epoch, batch {dl_tr.batch_size}, ảnh {cfg.in_w}x{cfg.in_h}")

    start, best, bad, step = 0, float("inf"), 0, 0
    last_path = run_dir / "last.pt"
    if a.resume and last_path.exists():
        ck = load_raw(last_path, dev)
        model.load_state_dict(ck["raw"])
        ema.m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start, best, bad, step = ck["epoch"], ck["best"], ck["bad"], ck["step"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(step):                                # đưa lịch learning rate về đúng vị trí
                sched.step()
        print(f"Tiếp tục từ epoch {start} (val tốt nhất {best:.2f}px)")
    elif a.resume:
        print("Không thấy last.pt, huấn luyện từ đầu")

    log_path = run_dir / "log.csv"
    new_log = not (a.resume and log_path.exists())
    logf = open(log_path, "w" if new_log else "a", newline="", encoding="utf-8")
    lw = csv.writer(logf)
    if new_log:
        lw.writerow(["epoch", "train_loss", "val_loss", "val_px", "val_median", "val_pck10",
                     "val_gross_img", "val_swap_img", "sec"])

    # ------------------------------------------------------------------ vòng huấn luyện
    try:
        for ep in range(start + 1, cfg.epochs + 1):
            t0 = time.time()
            model.train()
            tl, nb = 0.0, 0
            for x, hm, valid, *_ in dl_tr:
                x, hm, valid = x.to(dev, non_blocking=True), hm.to(dev, non_blocking=True), valid.to(dev)
                with torch.autocast(device_type=dev.type, enabled=use_amp):
                    pred = model(x)
                loss = heatmap_loss(pred, hm, valid, cfg.fg_weight, cfg.ohkm_k)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                step += 1
                ema.update(model, step)
                tl += loss.item()
                nb += 1
            s = summarize(collect_predictions(ema.m, dl_va, dev, cfg), cfg, True)
            sec = time.time() - t0
            px = s["px"] if not math.isnan(s["px"]) else float("inf")
            mark = ""
            if px < best:
                best, bad, mark = px, 0, "  *"
                save_checkpoint(run_dir / "best.pt", ema.m, cfg, epoch=ep, val_px=float(best))
            else:
                bad += 1
            torch.save({"model": ema.m.state_dict(), "raw": model.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": ep, "best": best, "bad": bad, "step": step,
                        "cfg": cfg.to_dict()}, last_path)
            print(f"ep {ep:3d}/{cfg.epochs}  train {tl / max(nb, 1):.5f}  val {s['loss']:.5f}  err {s['px']:.1f}px  "
                  f"med {s['median']:.1f}  PCK@10% {s['pck10']:.3f}  lệch xa {s['gross_img'] * 100:.1f}%  "
                  f"nhầm ngón {s['swap_img'] * 100:.1f}%  {sec:.0f}s{mark}")
            lw.writerow([ep, tl / max(nb, 1), s["loss"], s["px"], s["median"], s["pck10"],
                         s["gross_img"], s["swap_img"], round(sec, 1)])
            logf.flush()
            if bad >= cfg.patience:
                print(f"Dừng sớm: val không cải thiện sau {cfg.patience} epoch.")
                break
    except KeyboardInterrupt:
        print("\nĐã dừng bằng Ctrl+C. best.pt vẫn giữ epoch tốt nhất; dùng --resume để chạy tiếp.")
    finally:
        logf.close()

    # ------------------------------------------------------------------ kết quả cuối
    best_path = run_dir / "best.pt"
    if not best_path.exists():
        print("Chưa có best.pt (chưa xong epoch nào).")
        return
    mb, cfg_b, ck = load_checkpoint(best_path, dev)
    res = {"best_epoch": ck.get("epoch"), "val_px": ck.get("val_px")}
    print(f"\n=== Mô hình tốt nhất: epoch {ck.get('epoch')} ===")
    for name, dl in (("val", dl_va), ("test", dl_te)):
        pr = collect_predictions(mb, dl, dev, cfg_b)
        res[name] = summarize(pr, cfg_b, True)
        res[name + "_all"] = summarize(pr, cfg_b, False)
        print(f"[{name}] (không tính nhóm {', '.join(cfg_b.exclude_vis)}) {format_summary(res[name])}")
    (run_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    if cfg.deploy_dir:
        try:
            print("\n" + export_run(run_dir, Path(cfg.deploy_dir) / run_dir.name, cfg.deploy_fp16))
        except Exception as e:                                # lỗi chép không được làm hỏng kết quả train
            print(f"\nKhông xuất được bản gọn sang {cfg.deploy_dir}: {e}")
    print(f"\nBáo cáo chi tiết và ảnh lỗi:  python evaluate.py --run {run_dir} --split test --bench")


if __name__ == "__main__":
    main()