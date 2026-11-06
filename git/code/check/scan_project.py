"""Quét dự án: phân bố mã nguồn, tập tin, ảnh, video, mô hình...; rồi gợi ý phần nào lên Git, phần nào lên Google Drive.

    python scan_project.py                                   # quét D:\\0_HT\\A_DATN\\SF2026_H2R_Hand
    python scan_project.py --root D:\\duong\\dan\\khac --out scan_out
    python scan_project.py --dups                            # thêm: tìm file trùng nội dung (chậm hơn một chút)

Không sửa/xoá/di chuyển bất cứ file nào, chỉ ĐỌC. Kết quả trong thư mục --out (mặc định scan_out):
    project_scan.txt         báo cáo đầy đủ (cũng in ra màn hình)
    git_manifest.csv         file nên đưa lên Git
    drive_manifest.csv       file nên đưa lên Drive
    gitignore_suggested.txt  nội dung .gitignore đề xuất
Cần tuỳ chọn: opencv-python (đọc độ phân giải ảnh, thời lượng video). Không có thì bỏ qua phần đó.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import sys
from pathlib import Path
sys.path.insert(0, str(next(p / "common" for p in Path(__file__).resolve().parents if (p / "common").is_dir())))

from config import ROOT

try:
    import cv2
except Exception:
    cv2 = None

SKIP_DIRS = {".venv", "venv", "env", ".git", "__pycache__", "node_modules", ".idea", ".mypy_cache", ".pytest_cache",
             ".ipynb_checkpoints", "$RECYCLE.BIN", "System Volume Information"}
CATS = {
    "code": {".py", ".ipynb", ".js", ".ts", ".c", ".cpp", ".h", ".hpp", ".ino", ".bat", ".sh", ".ps1", ".java", ".cs", ".m", ".ipynb"},
    "van ban/cau hinh": {".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".csv", ".xml", ".tsv", ".log", ".rst"},
    "tai lieu (pdf/office)": {".pdf", ".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls"},
    "anh": {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"},
    "video": {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm"},
    "am thanh": {".wav", ".mp3", ".flac"},
    "mo hinh/trong so": {".pt", ".pth", ".ckpt", ".onnx", ".caffemodel", ".tflite", ".h5", ".safetensors", ".npz", ".npy", ".pkl", ".task", ".engine"},
    "nen": {".zip", ".rar", ".7z", ".tar", ".gz", ".tgz"},
}
EXT2CAT = {e: c for c, es in CATS.items() for e in es}
GIT_MAX = 5 * 1024 * 1024                    # file văn bản/code lớn hơn mức này -> nên lên Drive
GH_WARN, GH_BLOCK = 50 * 1024 * 1024, 100 * 1024 * 1024

PROJ = next((p for p in Path(__file__).resolve().parents if p.name == "H2R_Hand"), ROOT.parent)

def human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024


def cat_of(p: Path) -> str:
    return EXT2CAT.get(p.suffix.lower(), "khac")


def where(rel: Path, cat: str, size: int) -> str:
    """GIT | DRIVE | IGNORE (không nên lưu ở đâu ngoài máy)."""
    if size >= GH_BLOCK:
        return "DRIVE"
    if cat in ("anh", "video", "am thanh", "mo hinh/trong so", "nen", "tai lieu (pdf/office)"):
        return "DRIVE"
    if cat in ("code", "van ban/cau hinh"):
        return "GIT" if size <= GIT_MAX else "DRIVE"
    return "GIT" if size <= 1024 * 1024 else "DRIVE"


def walk(root: Path):
    skipped = {}
    for dp, dns, fns in os.walk(root):
        keep = []
        for d in dns:
            if d in SKIP_DIRS:
                skipped[str(Path(dp, d))] = skipped.get(str(Path(dp, d)), 0)
            else:
                keep.append(d)
        dns[:] = keep
        for f in fns:
            p = Path(dp, f)
            try:
                yield p, p.stat().st_size
            except OSError:
                pass
    return skipped


def dir_size(p: Path) -> tuple:
    n = s = 0
    for dp, _, fns in os.walk(p):
        for f in fns:
            try:
                s += os.path.getsize(os.path.join(dp, f))
                n += 1
            except OSError:
                pass
    return n, s


def count_py(p: Path):
    code = com = blank = 0
    try:
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            t = line.strip()
            if not t:
                blank += 1
            elif t.startswith("#"):
                com += 1
            else:
                code += 1
    except OSError:
        pass
    return code, com, blank


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT), help="mặc định: thư mục gốc dự án (có .git hoặc data)")
    ap.add_argument("--out", default=str(PROJ / "git" / "scan_out"))
    ap.add_argument("--top", type=int, default=15, help="số file lớn nhất cần liệt kê")
    ap.add_argument("--dups", action="store_true", help="tìm file trùng nội dung")
    ap.add_argument("--sample", type=int, default=150, help="số ảnh lấy mẫu để đo độ phân giải")
    a = ap.parse_args()
    root = Path(a.root)
    if not root.is_dir():
        raise SystemExit(f"Không thấy thư mục: {root}")

    files = []
    skipped = set()
    for dp, dns, fns in os.walk(root):
        for d in list(dns):
            if d in SKIP_DIRS:
                skipped.add(Path(dp, d))
                dns.remove(d)
        for f in fns:
            p = Path(dp, f)
            try:
                files.append((p, p.stat().st_size))
            except OSError:
                pass

    L = []
    P = L.append
    P(f"===== QUÉT DỰ ÁN: {root} =====")
    tot = sum(s for _, s in files)
    P(f"Tổng: {len(files)} file, {human(tot)} (chưa tính thư mục bị bỏ qua)")
    if skipped:
        P("Thư mục bị bỏ qua (môi trường/cache, KHÔNG nên lên Git/Drive):")
        for d in sorted(skipped):
            n, s = dir_size(d)
            P(f"   {d.relative_to(root)}  -  {n} file, {human(s)}")

    by_cat = defaultdict(lambda: [0, 0])
    for p, s in files:
        c = cat_of(p)
        by_cat[c][0] += 1
        by_cat[c][1] += s
    P("\n-- 1. Theo loại tập tin --")
    P(f"{'Loai':26s}{'so file':>9s}{'dung luong':>14s}{'%':>7s}")
    for c, (n, s) in sorted(by_cat.items(), key=lambda x: -x[1][1]):
        P(f"{c:26s}{n:9d}{human(s):>14s}{s / max(tot, 1) * 100:6.1f}%")

    P("\n-- 2. Theo thư mục cấp 1 (số file / dung lượng / loại chiếm nhiều nhất) --")
    top = defaultdict(lambda: [0, 0, Counter()])
    for p, s in files:
        rel = p.relative_to(root)
        key = rel.parts[0] if len(rel.parts) > 1 else "(file ngoài cùng)"
        top[key][0] += 1
        top[key][1] += s
        top[key][2][cat_of(p)] += s
    for k, (n, s, c) in sorted(top.items(), key=lambda x: -x[1][1]):
        P(f"  {k:32s}{n:7d} file {human(s):>10s}   chủ yếu: {c.most_common(1)[0][0]}")

    # ---------------------------------------------------------------- mã nguồn
    py = [(p, s) for p, s in files if p.suffix.lower() == ".py"]
    P(f"\n-- 3. Mã nguồn Python: {len(py)} file --")
    tc = tm = tb = 0
    rows = []
    for p, s in py:
        c, m, b = count_py(p)
        tc, tm, tb = tc + c, tm + m, tb + b
        rows.append((c, m, b, p.relative_to(root)))
    P(f"Tổng: {tc} dòng code, {tm} dòng chú thích riêng, {tb} dòng trống")
    for c, m, b, r in sorted(rows, reverse=True)[:25]:
        P(f"   {c:6d} dòng  {str(r)}")
    other = Counter(p.suffix.lower() for p, _ in files if cat_of(p) == "code" and p.suffix.lower() != ".py")
    if other:
        P("Code ngôn ngữ khác:", dict(other)) if False else P("Code ngôn ngữ khác: " + str(dict(other)))

    # ---------------------------------------------------------------- ảnh
    imgs = [(p, s) for p, s in files if cat_of(p) == "anh"]
    P(f"\n-- 4. Ảnh: {len(imgs)} file, {human(sum(s for _, s in imgs))} --")
    if imgs:
        P("Theo thư mục chứa ảnh: " + ", ".join(f"{str(d.relative_to(root)) or '.'}: {n}" for d, n in
                                                Counter(p.parent for p, _ in imgs).most_common(8)))
        P("Theo phần mở rộng: " + str(dict(Counter(p.suffix.lower() for p, _ in imgs))))
        groups = Counter(re.sub(r"\d+$", "#", p.stem) for p, _ in imgs)
        P("Theo mẫu tên (số thay bằng #): " + ", ".join(f"{k}: {v}" for k, v in groups.most_common(8)))
        sizes = [s for _, s in imgs]
        P(f"Dung lượng mỗi ảnh: nhỏ nhất {human(min(sizes))}, trung bình {human(sum(sizes) / len(sizes))}, lớn nhất {human(max(sizes))}")
        if cv2 is not None:
            step = max(1, len(imgs) // a.sample)
            res = Counter()
            for p, _ in imgs[::step][: a.sample]:
                im = cv2.imread(str(p))
                if im is not None:
                    res[f"{im.shape[1]}x{im.shape[0]}"] += 1
            P(f"Độ phân giải (lấy mẫu {sum(res.values())} ảnh): " + str(dict(res.most_common(5))))

    # ---------------------------------------------------------------- video
    vids = [(p, s) for p, s in files if cat_of(p) == "video"]
    P(f"\n-- 5. Video: {len(vids)} file, {human(sum(s for _, s in vids))} --")
    for p, s in sorted(vids, key=lambda x: -x[1])[:20]:
        info = ""
        if cv2 is not None:
            cap = cv2.VideoCapture(str(p))
            if cap.isOpened():
                fps, n = cap.get(cv2.CAP_PROP_FPS) or 0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                info = f"  {int(cap.get(3))}x{int(cap.get(4))} @{fps:.0f}fps, {n / fps if fps else 0:.0f}s"
            cap.release()
        P(f"   {human(s):>10s}  {p.relative_to(root)}{info}")

    # ---------------------------------------------------------------- mô hình / runs
    w = [(p, s) for p, s in files if cat_of(p) == "mo hinh/trong so"]
    P(f"\n-- 6. Mô hình / trọng số: {len(w)} file, {human(sum(s for _, s in w))} --")
    for p, s in sorted(w, key=lambda x: -x[1])[:20]:
        P(f"   {human(s):>10s}  {p.relative_to(root)}")
    runs = [d for d in root.rglob("runs/*") if d.is_dir() and not any(x in SKIP_DIRS for x in d.parts)]
    if runs:
        P("Các lần huấn luyện (runs/*): " + ", ".join(f"{d.name} ({human(dir_size(d)[1])})" for d in sorted(runs)))

    # ---------------------------------------------------------------- lớn nhất
    P(f"\n-- 7. {a.top} file lớn nhất --")
    for p, s in sorted(files, key=lambda x: -x[1])[: a.top]:
        flag = "  <-- VƯỢT 100MB: GitHub CHẶN" if s >= GH_BLOCK else "  <-- >50MB: GitHub cảnh báo" if s >= GH_WARN else ""
        P(f"   {human(s):>10s}  {p.relative_to(root)}{flag}")

    if a.dups:
        P("\n-- 8. File trùng nội dung --")
        buckets = defaultdict(list)
        for p, s in files:
            if s > 0:
                buckets[s].append(p)
        n_dup = 0
        for s, ps in buckets.items():
            if len(ps) < 2:
                continue
            hs = defaultdict(list)
            for p in ps:
                h = hashlib.md5()
                with open(p, "rb") as f:
                    h.update(f.read(1 << 20))
                hs[h.hexdigest()].append(p)
            for ps2 in hs.values():
                if len(ps2) > 1:
                    n_dup += len(ps2) - 1
                    P(f"   {human(s):>10s}  " + "  =  ".join(str(x.relative_to(root)) for x in ps2[:4]))
        P(f"   (so sánh {1 << 20 >> 20}MB đầu của file cùng kích thước) Tổng số bản trùng: {n_dup}")

    # ---------------------------------------------------------------- Git / Drive
    git, drive = [], []
    for p, s in files:
        rel = p.relative_to(root)
        (git if where(rel, cat_of(p), s) == "GIT" else drive).append((rel, s, cat_of(p)))
    P("\n-- 9. GỢI Ý: GIT hay DRIVE --")
    P(f"GIT   : {len(git)} file, {human(sum(s for _, s, _ in git))}  (mã nguồn, cấu hình, nhãn JSON, nhật ký/báo cáo nhỏ)")
    P(f"DRIVE : {len(drive)} file, {human(sum(s for _, s, _ in drive))}  (ảnh, video, trọng số, file lớn, tài liệu nhị phân)")
    P("Quy tắc: Git quản lý phiên bản MÃ và văn bản nhỏ (đọc được, so sánh được); Drive giữ dữ liệu nặng và kết quả.")
    P("  Git   : *.py, README, requirements.txt, config.json, exclude.txt, file nhãn COCO (.json nếu < 5MB),")
    P("          runs/*/config.json, log.csv, results.json, report_*.txt, splits.json (nhỏ, giúp tái lập kết quả)")
    P("  Drive : IMG/, video, runs/*/best.pt (last.pt có thể bỏ), models/*.caffemodel|*.task, ảnh eval_*/ compare_*/ audit/, báo cáo Word/PDF")
    P("  Không lưu ở đâu: .venv, __pycache__, shot_*.jpg tạm. Môi trường tái tạo bằng requirements.txt (pip freeze).")
    big = [(r, s) for r, s, _ in git if s >= GH_WARN]
    if big:
        P("CẢNH BÁO: file này được xếp vào Git nhưng quá lớn: " + str(big))
    P("Lưu ý nhãn: file nhãn COCO (JSON) rất quan trọng và nhỏ -> nên có trong Git VÀ một bản trên Drive cùng IMG/ để khớp nhau.")

    ign = ["# môi trường & cache", ".venv/", "venv/", "__pycache__/", "*.pyc", ".ipynb_checkpoints/", "",
           "# dữ liệu nặng -> để trên Drive", "IMG/", "*.mp4", "*.avi", "*.mov", "*.zip", "*.rar", "*.7z", "",
           "# trọng số, kết quả sinh ra được", "*.pt", "*.pth", "*.ckpt", "*.onnx", "*.caffemodel", "*.task",
           "runs/*/eval_*/", "runs/*/audit/", "runs/*/compare_*/", "runs/*/*.png", "shot_*.jpg", "so_sanh*.mp4", "",
           "# giữ lại nhật ký nhỏ của mỗi lần train (bỏ chú thích 2 dòng dưới nếu .pt đã bị chặn ở trên vẫn muốn tạo ngoại lệ)",
           "!runs/*/config.json", "!runs/*/log.csv", "!runs/*/results.json", "!runs/*/splits.json", "!runs/*/report_*.txt",
           "!runs/*/errors_*.csv", "", "scan_out/"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = "\n".join(L)
    (out / "project_scan.txt").write_text(rep, encoding="utf-8")
    for name, rows_ in (("git_manifest.csv", git), ("drive_manifest.csv", drive)):
        with open(out / name, "w", newline="", encoding="utf-8-sig") as f:
            cw = csv.writer(f)
            cw.writerow(["duong_dan", "dung_luong_byte", "loai"])
            for r, s, c in sorted(rows_, key=lambda x: str(x[0])):
                cw.writerow([str(r), s, c])
    (out / "gitignore_suggested.txt").write_text("\n".join(ign) + "\n", encoding="utf-8")
    print(rep)
    print(f"\nĐã ghi vào {out.resolve()}: project_scan.txt, git_manifest.csv, drive_manifest.csv, gitignore_suggested.txt")


if __name__ == "__main__":
    main()