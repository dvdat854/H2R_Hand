"""Xuất bản mô hình gọn (chỉ thứ cần để chạy) sang một thư mục khác, ví dụ git\\data\\runs\\exp1.
train.py tự gọi hàm này khi huấn luyện xong nếu config.deploy_dir được đặt; export_deploy.py gọi tay cho một lần train cũ."""
from __future__ import annotations

import shutil
from pathlib import Path
import argparse
import torch

SMALL = ["config.json", "results.json", "log.csv", "splits.json"]


def _load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def export_run(src, dst, fp16: bool = True) -> str:
    """Chép best.pt (đã bỏ optimizer..., tuỳ chọn float16) + các file nhỏ sang dst. Trả về dòng thông báo."""
    src, dst = Path(src), Path(dst)
    if not (src / "best.pt").exists():
        raise FileNotFoundError(f"Không thấy {src / 'best.pt'}")
    dst.mkdir(parents=True, exist_ok=True)
    ck = _load(src / "best.pt")
    sd = ck["model"]
    if fp16:
        sd = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
    out = {"model": sd, "cfg": ck["cfg"], "epoch": ck.get("epoch"), "val_px": ck.get("val_px"),
           "export": "fp16" if fp16 else "fp32"}
    torch.save(out, dst / "best.pt")
    copied = []
    for name in SMALL + [p.name for p in src.glob("report_*.txt")]:
        f = src / name
        if f.exists():
            shutil.copy2(f, dst / name)
            copied.append(name)
    mb = (dst / "best.pt").stat().st_size / 1e6
    note = f"  (>= 50MB: GitHub sẽ cảnh báo)" if mb >= 50 else ""
    return (f"Đã xuất bản gọn vào {dst.resolve()}: best.pt {mb:.1f} MB ({out['export']}, epoch {out['epoch']}){note}; "
            f"file nhỏ: {', '.join(copied) or 'không có'}")
    
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--fp16", action="store_true")
    a = ap.parse_args()
    print(f"Nguồn : {a.run}")
    print(f"Đích  : {a.dest}  (fp16={a.fp16})")
    print(export_run(a.run, a.dest, a.fp16))


if __name__ == "__main__":
    main()