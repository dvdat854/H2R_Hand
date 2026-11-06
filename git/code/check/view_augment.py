"""Xem toàn bộ biến thể (augmentation) của từng ảnh để kiểm tra nhãn có còn đúng chỗ không.
Gọi data_pipeline.py; mọi biến thể sinh trong bộ nhớ, không lưu file.

Cài (một lần):  pip install matplotlib
Chạy:
    python view_augment.py            # dùng đường dẫn trong config.py
    python view_augment.py --json person_keypoints_default.json --images D:\\...\\IMG
    python view_augment.py --json ... --images ... --split test --vis occluded --start 25

Phím tắt:  ← / →  (hoặc a / d) ảnh trước / sau      r  tạo lại biến thể ngẫu nhiên
           k  bật/tắt hiển thị keypoint             Home / End  về ảnh đầu / cuối      q  thoát
Tiêu đề đỏ = biến thể đó làm một số điểm văng ra ngoài khung (các điểm này bị bỏ qua khi tính loss).
"""
import argparse
import math
import textwrap

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, TextBox

import sys
from pathlib import Path
sys.path.insert(0, str(next(p / "common" for p in Path(__file__).resolve().parents if (p / "common").is_dir())))

from config import Config
from data_pipeline import AugConfig, HandDataPipeline, K, SKELETON, _COLS


# bỏ các phím tắt mặc định của matplotlib trùng với phím của chương trình này
for key in ("keymap.xscale", "keymap.yscale", "keymap.back", "keymap.forward", "keymap.home",
            "keymap.pan", "keymap.zoom", "keymap.grid", "keymap.grid_minor", "keymap.fullscreen"):
    plt.rcParams[key] = []

SPLITS = ["train", "val", "test", "all"]
VIS = ["all", "visible", "occluded", "invisible"]


class Viewer:
    def __init__(self, pipe, split="train", vis="all", start=1, cols=6, n_random=6, seed=0,
                 hide_empty=False, figsize=(16, 9)):
        self.pipe, self.cols, self.n_random, self.seed, self.hide_empty = pipe, cols, n_random, seed, hide_empty
        self.sets = pipe.split()
        self.sets["all"] = pipe.records
        self.split, self.vis = split, vis
        self.salt, self.show_kp = 0, True
        self.axes, self.artists = [], []
        self.fig = plt.figure(figsize=figsize)
        try:
            self.fig.canvas.manager.set_window_title("Kiểm tra biến thể dữ liệu")
        except Exception:
            pass
        self.head = self.fig.text(0.5, 0.972, "", ha="center", va="center", fontsize=12, weight="bold")
        self.sub = self.fig.text(0.5, 0.945, "", ha="center", va="center", fontsize=9, color="#555")
        self._build_widgets()
        self._refilter(start - 1)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    # ------------------------------------------------------------------ giao diện
    def _build_widgets(self):
        f = self.fig

        def btn(x, w, label, cb):
            b = Button(f.add_axes([x, 0.015, w, 0.055]), label)
            b.on_clicked(cb)
            return b

        self.b_prev = btn(0.01, 0.10, "◀ Trước", lambda e: self.step(-1))
        self.b_next = btn(0.12, 0.10, "Sau ▶", lambda e: self.step(+1))
        self.b_regen = btn(0.24, 0.14, "Biến thể mới (r)", lambda e: self.regen())
        self.b_kp = btn(0.39, 0.13, "Keypoint: bật (k)", lambda e: self.toggle_kp())
        self.b_split = btn(0.53, 0.12, "Tập: train", lambda e: self.cycle("split"))
        self.b_vis = btn(0.66, 0.13, "Trạng thái: all", lambda e: self.cycle("vis"))
        self.tb = TextBox(f.add_axes([0.88, 0.015, 0.09, 0.055]), "Đến ảnh số ", initial="1")
        self.tb.on_submit(self._jump)

    def _ensure_axes(self, n):
        if len(self.axes) == n:
            return
        for ax in self.axes:
            ax.remove()
        rows = math.ceil(n / self.cols)
        x0, x1, y0, y1 = 0.005, 0.995, 0.085, 0.925
        w, h = (x1 - x0) / self.cols, (y1 - y0) / rows
        self.axes = []
        for i in range(n):
            r, c = divmod(i, self.cols)
            self.axes.append(self.fig.add_axes([x0 + c * w + 0.002, y1 - (r + 1) * h + 0.004, w - 0.004, h - 0.050]))
        self.artists = [[] for _ in range(n)]

    # ------------------------------------------------------------------ dữ liệu
    def _refilter(self, idx=0):
        recs = self.sets[self.split]
        if self.vis != "all":
            recs = [r for r in recs if r.vis == self.vis]
        if self.hide_empty:
            recs = [r for r in recs if r.inside.any()]
        self.recs = recs
        self.b_split.label.set_text(f"Tập: {self.split}")
        self.b_vis.label.set_text(f"Trạng thái: {self.vis}")
        self.i = min(max(idx, 0), max(len(recs) - 1, 0))
        self.salt = 0
        self.render()

    def step(self, d):
        if self.recs:
            self.i = (self.i + d) % len(self.recs)
            self.salt = 0
            self.render()

    def regen(self):
        self.salt += 1
        self.render()

    def toggle_kp(self):
        self.show_kp = not self.show_kp
        for tile in self.artists:
            for a in tile:
                a.set_visible(self.show_kp)
        self.b_kp.label.set_text(f"Keypoint: {'bật' if self.show_kp else 'tắt'} (k)")
        self.fig.canvas.draw_idle()

    def cycle(self, what):
        if what == "split":
            self.split = SPLITS[(SPLITS.index(self.split) + 1) % len(SPLITS)]
        else:
            self.vis = VIS[(VIS.index(self.vis) + 1) % len(VIS)]
        self._refilter(0)

    def _jump(self, text):
        try:
            self.i = min(max(int(text) - 1, 0), len(self.recs) - 1)
            self.salt = 0
            self.render()
        except ValueError:
            pass

    def _on_key(self, e):
        k = e.key
        if k in ("left", "a"):
            self.step(-1)
        elif k in ("right", "d"):
            self.step(+1)
        elif k == "r":
            self.regen()
        elif k == "k":
            self.toggle_kp()
        elif k == "home":
            self.i, self.salt = 0, 0
            self.render()
        elif k == "end":
            self.i, self.salt = max(len(self.recs) - 1, 0), 0
            self.render()

    # ------------------------------------------------------------------ vẽ
    def render(self):
        if not self.recs:
            self.head.set_text("Không có ảnh nào khớp bộ lọc")
            self.sub.set_text("")
            for ax in self.axes:
                ax.clear(); ax.axis("off")
            self.fig.canvas.draw_idle()
            return
        rec = self.recs[self.i]
        try:
            variants = self.pipe.make_variants(rec, self.n_random, self.seed + self.i * 1000 + self.salt)
        except FileNotFoundError as e:
            self.head.set_text(f"{rec.file}   —   ảnh {self.i + 1}/{len(self.recs)}")
            self.sub.set_text(f"KHÔNG ĐỌC ĐƯỢC ẢNH: {e}")
            for ax in self.axes:
                ax.clear(); ax.axis("off")
            self.artists = [[] for _ in self.axes]
            self.fig.canvas.draw_idle()
            return
        self._ensure_axes(len(variants))
        n_in = int(rec.inside.sum())
        for ax, art, s in zip(self.axes, self.artists, variants):
            ax.clear()
            art.clear()
            ax.imshow(s.image)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
            for a, b in SKELETON:
                if s.valid[a] and s.valid[b]:
                    art += ax.plot([s.kp[a, 0], s.kp[b, 0]], [s.kp[a, 1], s.kp[b, 1]], color="white", lw=1.0)
            for k in range(K):
                if s.valid[k]:
                    art.append(ax.scatter(s.kp[k, 0], s.kp[k, 1], s=28, color=np.array(_COLS[k]) / 255,
                                          edgecolors="black", linewidths=0.7, zorder=3))
            ax.set_xlim(0, self.pipe.in_w); ax.set_ylim(self.pipe.in_h, 0)
            lost = s.n_valid < n_in
            ax.set_title(f"{s.name}\n{s.n_valid}/{K} điểm hợp lệ", fontsize=7,
                         color="#c0392b" if lost else "black", pad=2)
            if s.name.startswith("Ngẫu"):          # mô tả các phép đã áp dụng, đặt trong ảnh cho khỏi tràn tiêu đề
                ax.text(0.01, 0.01, textwrap.fill(s.desc, 48), transform=ax.transAxes, fontsize=5.5,
                        color="white", va="bottom", ha="left", zorder=5,
                        bbox=dict(facecolor="black", alpha=0.55, pad=1.2, edgecolor="none"))
            for a in art:
                a.set_visible(self.show_kp)
        note = "   (cả 7 điểm nằm ngoài khung ảnh gốc)" if n_in == 0 else (f"   ({K - n_in} điểm gốc ngoài khung)" if n_in < K else "")
        self.head.set_text(f"{rec.file}   —   ảnh {self.i + 1}/{len(self.recs)}")
        self.sub.set_text(f"tập: {self.split} · trạng thái: {rec.vis} · image_id {rec.image_id} · "
                          f"biến thể lần {self.salt + 1}{note}")
        self.tb.set_val(str(self.i + 1))
        self.fig.canvas.draw_idle()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default=Config().json_path, help="mặc định lấy từ config.py")
    ap.add_argument("--images", default=Config().img_dir, help="mặc định lấy từ config.py")
    ap.add_argument("--split", choices=SPLITS, default="train")
    ap.add_argument("--vis", choices=VIS, default="all")
    ap.add_argument("--start", type=int, default=1, help="ảnh số mấy (bắt đầu từ 1)")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--n_random", type=int, default=6, help="số biến thể ngẫu nhiên kết hợp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--in_w", type=int, default=640)
    ap.add_argument("--in_h", type=int, default=352)
    ap.add_argument("--p_flip", type=float, default=None, help="ghi đè xác suất lật ngang của biến thể ngẫu nhiên")
    ap.add_argument("--hide_empty", action="store_true", help="ẩn ảnh có cả 7 điểm nằm ngoài khung")
    ap.add_argument("--export", default=None, help="chỉ lưu ảnh tổng hợp của ảnh --start ra file PNG rồi thoát")
    a = ap.parse_args()

    aug = Config().aug
    if a.p_flip is not None:
        aug.p_flip = a.p_flip
    pipe = HandDataPipeline(a.json, a.images, a.in_w, a.in_h, aug=aug)
    print(pipe.summary())
    v = Viewer(pipe, a.split, a.vis, a.start, a.cols, a.n_random, a.seed, a.hide_empty)
    if a.export:
        v.fig.savefig(a.export, dpi=110)
        print("Đã lưu", a.export)
        return
    try:                                   # phóng to cửa sổ (Windows / Tk)
        v.fig.canvas.manager.window.state("zoomed")
    except Exception:
        pass
    plt.show()


if __name__ == "__main__":
    main()