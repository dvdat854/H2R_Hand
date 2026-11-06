"""Tiền xử lý dữ liệu + sinh thêm dữ liệu huấn luyện ngay lúc chạy cho bài toán 7 keypoint bàn tay
(thumb, index, middle, ring, pinky, palm, wrist). Không phụ thuộc PyTorch (chỉ numpy + OpenCV).

Không lưu ảnh nào xuống đĩa: mỗi lần gọi, ảnh gốc được đọc rồi biến đổi ngay trong bộ nhớ.

Dùng nhanh:
    pipe = HandDataPipeline("person_keypoints_default.json", "IMG")
    sp = pipe.split()                        # {'train': [...], 'val': [...], 'test': [...]}
    s = pipe.train_sample(sp["train"][0])    # 1 biến thể ngẫu nhiên (đã augmentation)
    x, hm, valid = pipe.to_arrays(s)         # numpy: (3,H,W), (K,H/4,W/4), (K,) -> đưa vào mạng
    for v in pipe.make_variants(sp["train"][0]):  # toàn bộ biến thể của 1 ảnh (để kiểm tra bằng mắt)
        print(v.name, v.n_valid)
"""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

KEYPOINT_NAMES = ["thumb", "index", "middle", "ring", "pinky", "palm", "wrist"]
K = len(KEYPOINT_NAMES)
SKELETON = [(5, 1), (5, 3), (6, 5), (4, 5), (2, 5), (0, 5)]        # 0-based, theo CVAT
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ----------------------------------------------------------------------------- kiểu dữ liệu
@dataclass
class Record:
    """Một ảnh + nhãn gốc (toạ độ theo pixel ảnh gốc)."""
    file: str
    image_id: int
    width: int
    height: int
    kp: np.ndarray          # (K,2) float32
    inside: np.ndarray      # (K,) bool   - điểm nằm trong khung ảnh gốc
    size: float             # cạnh lớn của bbox bàn tay (dùng chuẩn hoá sai số)
    vis: str                # visible / occluded / invisible (thuộc tính CVAT cho cả bàn tay)
    cam: str = ""
    frame: int = 0


@dataclass
class Sample:
    """Một ảnh sau xử lý, ở kích thước đầu vào của mạng."""
    image: np.ndarray       # (H,W,3) uint8 RGB
    kp: np.ndarray          # (K,2) float32, px của ảnh đầu vào
    valid: np.ndarray       # (K,) bool - điểm hợp lệ để huấn luyện (trong khung gốc VÀ trong khung đầu vào)
    name: str = ""
    desc: str = ""
    rec: Optional[Record] = None

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())


@dataclass
class AugConfig:
    """Xác suất / khoảng tham số của các phép sinh dữ liệu. Đặt xác suất = 0 để tắt một phép."""
    # --- hình học ---
    p_rot_full: float = 0.6            # xác suất xoay toàn dải ±rot_full (còn lại xoay nhẹ ±rot_small)
    rot_full: float = 180.0
    rot_small: float = 25.0
    scale_range: Tuple[float, float] = (0.6, 1.4)
    shift_frac: float = 0.15           # dịch tối đa theo tỉ lệ kích thước ảnh
    p_flip: float = 0.0                # lật ngang: MẶC ĐỊNH TẮT vì chỉ dùng tay phải (lật tạo ra tay trái)
    p_persp: float = 0.2               # biến dạng phối cảnh nhẹ
    persp_strength: float = 0.06
    # --- ảnh ---
    p_motion_blur: float = 0.3
    p_gauss_blur: float = 0.2          # chỉ áp dụng khi không dính mờ chuyển động
    p_low_light: float = 0.3
    p_noise: float = 0.5
    p_jpeg: float = 0.2
    p_cutout: float = 0.35             # che ngẫu nhiên 1-2 khối (giả lập bị che khuất)
    # luôn áp dụng (nhẹ): độ sáng/tương phản, gamma, lệch màu
    max_tries: int = 6                 # thử lại nếu phép xoay/dịch làm mất gần hết điểm


# ----------------------------------------------------------------------------- hình học
def _T(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], np.float64)


def geom(w: int, h: int, angle: float = 0.0, scale: float = 1.0, flip: bool = False,
         tx: float = 0.0, ty: float = 0.0, persp: Optional[np.ndarray] = None) -> np.ndarray:
    """Ma trận 3x3 biến đổi trong hệ toạ độ ảnh đầu vào (w,h): [lật] -> [phối cảnh] -> xoay+phóng quanh tâm -> dịch."""
    cx, cy = w / 2, h / 2
    a = math.radians(angle)
    c, s = math.cos(a) * scale, math.sin(a) * scale
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)
    F = np.diag([-1.0 if flip else 1.0, 1.0, 1.0])
    P = persp if persp is not None else np.eye(3)
    return _T(cx + tx, cy + ty) @ R @ _T(-cx, -cy) @ _T(cx, cy) @ F @ _T(-cx, -cy) @ P


def random_persp(w: int, h: int, strength: float, rng: random.Random) -> np.ndarray:
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32([[rng.uniform(-strength * w, strength * w),
                             rng.uniform(-strength * h, strength * h)] for _ in range(4)])
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def apply_pts(kp: np.ndarray, M: np.ndarray) -> np.ndarray:
    p = np.concatenate([kp, np.ones((len(kp), 1), np.float32)], 1).astype(np.float64) @ M.T
    w = np.where(np.abs(p[:, 2:3]) < 1e-9, 1e-9, p[:, 2:3])
    return (p[:, :2] / w).astype(np.float32)


# ----------------------------------------------------------------------------- phép biến đổi ảnh
# Mỗi phép nhận ảnh float32 RGB trong [0,1], trả về ảnh cùng cỡ. Tham số để None = lấy ngẫu nhiên.
def op_gauss_blur(img, rng, sigma=None):
    return cv2.GaussianBlur(img, (0, 0), sigma if sigma is not None else rng.uniform(0.5, 1.5))


def op_motion_blur(img, rng, length=None, angle=None):
    k = length if length is not None else rng.choice([5, 7, 9, 11, 15])
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1
    ang = angle if angle is not None else rng.uniform(0, 180)
    ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D(((k - 1) / 2, (k - 1) / 2), ang, 1), (k, k))
    return cv2.filter2D(img, -1, ker / ker.sum()) if ker.sum() > 1e-6 else img


def op_brightness(img, rng, alpha=None, beta=None):
    a = alpha if alpha is not None else rng.uniform(0.6, 1.4)
    b = beta if beta is not None else rng.uniform(-0.1, 0.1)
    return np.clip(img * a + b, 0, 1)


def op_gamma(img, rng, gamma=None):
    return np.clip(img, 0, 1) ** (gamma if gamma is not None else rng.uniform(0.7, 1.4))


def op_color_gain(img, rng, gains=None):
    g = gains if gains is not None else [rng.uniform(0.9, 1.1) for _ in range(3)]
    return img * np.array(g, np.float32)


def op_low_light(img, rng, factor=None):
    return img * (factor if factor is not None else rng.uniform(0.3, 0.7))


def op_noise(img, rng, sigma=None):
    s = sigma if sigma is not None else rng.uniform(0.01, 0.08)
    g = np.random.default_rng(rng.getrandbits(32))
    return img + g.standard_normal(img.shape).astype(np.float32) * s


def op_jpeg(img, rng, quality=None):
    q = quality if quality is not None else rng.randint(20, 60)
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32) / 255 if ok else img


def op_cutout(img, rng, n=None):
    h, w = img.shape[:2]
    img = img.copy()
    for _ in range(n if n is not None else rng.randint(1, 2)):
        bw, bh = int(rng.uniform(.06, .22) * w), int(rng.uniform(.06, .22) * h)
        x0, y0 = rng.randint(0, w - bw), rng.randint(0, h - bh)
        img[y0:y0 + bh, x0:x0 + bw] = rng.uniform(0.1, 0.6)
    return img


# ----------------------------------------------------------------------------- pipeline chính
@dataclass
class _VariantSpec:
    name: str
    G: Optional[np.ndarray] = None                  # ma trận hình học (None = không đổi)
    ops: List[Tuple[str, dict]] = field(default_factory=list)


class HandDataPipeline:
    def __init__(self, json_path: str, img_dir: str, in_w: int = 640, in_h: int = 352,
                 stride: int = 4, sigma: float = 2.0, aug: Optional[AugConfig] = None):
        if in_w % 32 or in_h % 32:
            raise ValueError("in_w và in_h phải chia hết cho 32 (mạng ResNet giảm 32 lần)")
        self.json_path, self.img_dir = Path(json_path), Path(img_dir)
        self.in_w, self.in_h, self.stride, self.sigma = in_w, in_h, stride, sigma
        self.hm_w, self.hm_h = in_w // stride, in_h // stride
        self.aug = aug or AugConfig()
        self.records: List[Record] = self._load_records()

    # ------------------------------------------------------------------ tiền xử lý
    def _load_records(self) -> List[Record]:
        d = json.load(open(self.json_path, encoding="utf-8"))
        imgs = {i["id"]: i for i in d["images"]}
        recs = []
        for a in d["annotations"]:
            im = imgs[a["image_id"]]
            kp = np.array(a["keypoints"], np.float32).reshape(-1, 3)[:, :2]
            if len(kp) != K:
                raise ValueError(f"{im['file_name']}: có {len(kp)} điểm, cần {K}")
            w, h = im["width"], im["height"]
            # CVAT xuất cờ visibility=2 cho mọi điểm nên "trong khung" được suy từ toạ độ
            inside = (kp[:, 0] >= 0) & (kp[:, 0] < w) & (kp[:, 1] >= 0) & (kp[:, 1] < h)
            m = re.match(r"(.+?)_(\d+)\.", im["file_name"])
            recs.append(Record(
                file=im["file_name"], image_id=im["id"], width=w, height=h, kp=kp, inside=inside,
                size=max(a["bbox"][2], a["bbox"][3], 1.0),
                vis=a.get("attributes", {}).get("visibility", "visible"),
                cam=m.group(1) if m else "", frame=int(m.group(2)) if m else 0))
        return recs

    def split(self, ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15), group_size: int = 20,
              gap: int = 2, seed: int = 0) -> Dict[str, List[Record]]:
        """Chia train/val/test theo NHÓM frame liên tiếp.

        - Chuỗi thời gian được cắt thành các nhóm `group_size` frame liên tiếp (20 frame = 10 giây ở 2 ảnh/giây).
          Mỗi nhóm gồm ảnh của MỌI camera tại các frame đó (các camera chụp cùng thời điểm nên không bao giờ bị tách).
        - Các nhóm được xáo ngẫu nhiên (theo `seed`) rồi gán cho train/val/test theo `ratios`
          -> mỗi tập rải đều khắp video, không dồn vào một đoạn.
        - `gap`: bỏ `gap` frame của tập train/val nằm sát biên một nhóm thuộc tập khác (frame liền kề gần giống nhau)."""
        if abs(sum(ratios) - 1.0) > 1e-6:
            raise ValueError("ratios phải có tổng bằng 1")
        _, va_r, te_r = ratios
        frames = sorted({r.frame for r in self.records})
        n = len(frames)
        pos = {v: k for k, v in enumerate(frames)}
        ng = math.ceil(n / group_size)
        order = list(range(ng))
        random.Random(seed).shuffle(order)
        n_te, n_va = max(1, round(ng * te_r)), max(1, round(ng * va_r))
        te_g, va_g = set(order[:n_te]), set(order[n_te:n_te + n_va])
        label = ["test" if (k // group_size) in te_g else "val" if (k // group_size) in va_g else "train"
                 for k in range(n)]

        def near(k, names):
            return any(label[j] in names for j in range(max(0, k - gap), min(n, k + gap + 1)))

        out = {"train": [], "val": [], "test": []}
        for r in self.records:
            k = pos[r.frame]
            lab = label[k]
            if lab == "train" and near(k, ("val", "test")):
                continue
            if lab == "val" and near(k, ("test",)):
                continue
            out[lab].append(r)
        return out

    @staticmethod
    def hand_angle(r: Record) -> float:
        """Hướng tay: góc (độ) của vector cổ tay -> tâm bàn tay; 0 = sang phải, 90 = xuống dưới."""
        return float(np.degrees(np.arctan2(r.kp[5, 1] - r.kp[6, 1], r.kp[5, 0] - r.kp[6, 0])))

    def split_report(self, sp: Dict[str, List[Record]]) -> str:
        """Bảng kiểm tra xem các tập có phân bố giống nhau không (trạng thái tay, camera, hướng tay)."""
        bins = np.linspace(-180, 180, 9)
        lines = []
        for name, rs in sp.items():
            if not rs:
                continue
            n = len(rs)
            vis = {v: sum(r.vis == v for r in rs) / n * 100 for v in ("visible", "occluded", "invisible")}
            cams = sorted({r.cam for r in self.records})
            cam = " ".join(f"{c}:{sum(r.cam == c for r in rs) / n * 100:.0f}%" for c in cams)
            h, _ = np.histogram([self.hand_angle(r) for r in rs], bins)
            lines.append(f"  {name:5s} n={n:5d} | visible {vis['visible']:4.1f}% occluded {vis['occluded']:4.1f}% "
                         f"invisible {vis['invisible']:4.1f}% | {cam} | hướng tay (8 dải 45°, %): "
                         + " ".join(f"{x / n * 100:3.0f}" for x in h))
        return "\n".join(lines)

    @classmethod
    def from_config(cls, cfg) -> "HandDataPipeline":
        """Tạo từ đối tượng cấu hình (xem config.py): json_path, img_dir, in_w, in_h, stride, sigma, aug."""
        return cls(cfg.json_path, cfg.img_dir, cfg.in_w, cfg.in_h, cfg.stride, cfg.sigma, cfg.aug)

    def sampling_weights(self, recs: Sequence[Record], hard_w: float = 2.0) -> List[float]:
        """Trọng số lấy mẫu (dùng cho WeightedRandomSampler): tay occluded/invisible được chọn nhiều hơn;
        ảnh có CẢ 7 điểm nằm ngoài khung có trọng số 0 vì không có điểm hợp lệ nào để học."""
        return [0.0 if not r.inside.any() else (1.0 if r.vis == "visible" else hard_w) for r in recs]

    def missing_images(self, recs: Optional[Sequence[Record]] = None) -> List[str]:
        return [r.file for r in (recs or self.records) if not (self.img_dir / r.file).exists()]

    def summary(self, splits: Optional[Dict[str, List[Record]]] = None) -> str:
        sp = splits if splits is not None else self.split()
        vis = {}
        for r in self.records:
            vis[r.vis] = vis.get(r.vis, 0) + 1
        out_pts = int(sum((~r.inside).sum() for r in self.records))
        empty = sum(not r.inside.any() for r in self.records)
        miss = self.missing_images()
        lines = [f"Số ảnh: {len(self.records)}   đầu vào mạng: {self.in_w}x{self.in_h}   heatmap: {self.hm_w}x{self.hm_h}",
                 f"Chia: " + ", ".join(f"{k} {len(v)}" for k, v in sp.items()),
                 f"Trạng thái tay: {vis}",
                 f"Điểm nằm ngoài khung ảnh gốc: {out_pts}/{len(self.records) * K}; "
                 f"ảnh có cả {K} điểm ngoài khung (không dùng để học): {empty}",
                 f"Ảnh thiếu trên đĩa: {len(miss)}" + (f"  (vd {miss[:3]})" if miss else ""),
                 "Phân bố từng tập:", self.split_report(sp)]
        return "\n".join(lines)

    def read_image(self, rec: Record) -> np.ndarray:
        img = cv2.imread(str(self.img_dir / rec.file))
        if img is None:
            raise FileNotFoundError(self.img_dir / rec.file)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def base_matrix(self, rec: Record) -> np.ndarray:
        """Letterbox: thu nhỏ giữ tỉ lệ để vừa khung đầu vào, căn góc trên-trái, viền đen."""
        s = min(self.in_w / rec.width, self.in_h / rec.height)
        return np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]], np.float64)

    def _warp(self, rec: Record, img: np.ndarray, G: Optional[np.ndarray]) -> Sample:
        """Một lần warp duy nhất (letterbox + biến đổi hình học) để tránh nội suy hai lần."""
        M = (G if G is not None else np.eye(3)) @ self.base_matrix(rec)
        out = cv2.warpPerspective(img, M, (self.in_w, self.in_h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        kp = apply_pts(rec.kp, M)
        inb = (kp[:, 0] >= 0) & (kp[:, 0] < self.in_w) & (kp[:, 1] >= 0) & (kp[:, 1] < self.in_h)
        return Sample(out, kp, rec.inside & inb, rec=rec)

    def make_heatmaps(self, kp: np.ndarray, valid: np.ndarray) -> np.ndarray:
        hm = np.zeros((K, self.hm_h, self.hm_w), np.float32)
        gx, gy = np.arange(self.hm_w), np.arange(self.hm_h)[:, None]
        for k in range(K):
            if valid[k]:
                mx, my = kp[k] / self.stride
                hm[k] = np.exp(-((gx - mx) ** 2 + (gy - my) ** 2) / (2 * self.sigma ** 2))
        return hm

    def to_arrays(self, s: Sample) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample -> (x (3,H,W) đã chuẩn hoá ImageNet, heatmap (K,h,w), valid (K,) float32)."""
        x = ((s.image.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy()
        return x, self.make_heatmaps(s.kp, s.valid), s.valid.astype(np.float32)

    # ------------------------------------------------------------------ sinh dữ liệu
    def eval_sample(self, rec: Record) -> Sample:
        """Chỉ tiền xử lý (letterbox), không augmentation - dùng cho val/test/dự đoán."""
        s = self._warp(rec, self.read_image(rec), None)
        s.name, s.desc = "Gốc", "chỉ letterbox"
        return s

    def _random_geometry(self, rng: random.Random) -> Tuple[np.ndarray, str]:
        a, w, h = self.aug, self.in_w, self.in_h
        full = rng.random() < a.p_rot_full
        ang = rng.uniform(-a.rot_full, a.rot_full) if full else rng.uniform(-a.rot_small, a.rot_small)
        sc = math.exp(rng.uniform(math.log(a.scale_range[0]), math.log(a.scale_range[1])))
        flip = rng.random() < a.p_flip
        tx, ty = rng.uniform(-a.shift_frac, a.shift_frac) * w, rng.uniform(-a.shift_frac, a.shift_frac) * h
        persp = random_persp(w, h, a.persp_strength, rng) if rng.random() < a.p_persp else None
        d = f"xoay {ang:.0f}°, phóng ×{sc:.2f}" + (", lật" if flip else "") + (", phối cảnh" if persp is not None else "")
        return geom(w, h, ang, sc, flip, tx, ty, persp), d

    def _random_ops(self, rng: random.Random) -> List[Tuple[str, dict]]:
        a, ops = self.aug, []
        if rng.random() < a.p_motion_blur:
            ops.append(("motion_blur", {}))
        elif rng.random() < a.p_gauss_blur:
            ops.append(("gauss_blur", {}))
        ops += [("brightness", {}), ("gamma", {}), ("color_gain", {})]
        if rng.random() < a.p_low_light:
            ops.append(("low_light", {}))
        if rng.random() < a.p_noise:
            ops.append(("noise", {}))
        if rng.random() < a.p_jpeg:
            ops.append(("jpeg", {}))
        if rng.random() < a.p_cutout:
            ops.append(("cutout", {}))
        return ops

    _OPS = {"gauss_blur": op_gauss_blur, "motion_blur": op_motion_blur, "brightness": op_brightness,
            "gamma": op_gamma, "color_gain": op_color_gain, "low_light": op_low_light,
            "noise": op_noise, "jpeg": op_jpeg, "cutout": op_cutout}

    def _apply_ops(self, s: Sample, ops, rng) -> Sample:
        if ops:
            img = s.image.astype(np.float32) / 255
            for name, kw in ops:
                img = self._OPS[name](img, rng, **kw)
            s.image = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
        return s

    def train_sample(self, rec: Record, rng: Optional[random.Random] = None, img: Optional[np.ndarray] = None) -> Sample:
        """Một biến thể ngẫu nhiên, đúng như dùng lúc huấn luyện. Truyền rng để tái lập kết quả."""
        rng = rng or random.Random()
        img = img if img is not None else self.read_image(rec)
        need = min(4, int(rec.inside.sum()))
        for _ in range(self.aug.max_tries):                  # tránh biến thể làm mất gần hết điểm
            G, d = self._random_geometry(rng)
            s = self._warp(rec, img, G)
            if s.n_valid >= need:
                break
        ops = self._random_ops(rng)
        s = self._apply_ops(s, ops, rng)
        s.desc = d + "".join(f", {n}" for n, _ in ops if n not in ("brightness", "gamma", "color_gain"))
        return s

    def _variant_specs(self, rng: random.Random) -> List[_VariantSpec]:
        w, h = self.in_w, self.in_h
        g = lambda **kw: geom(w, h, **kw)
        return [
            _VariantSpec("Xoay +30°", g(angle=30)), _VariantSpec("Xoay −30°", g(angle=-30)),
            _VariantSpec("Xoay +90°", g(angle=90)), _VariantSpec("Xoay −90°", g(angle=-90)),
            _VariantSpec("Xoay 180°", g(angle=180)),
            _VariantSpec("Lật ngang", g(flip=True)), _VariantSpec("Lật ngang + xoay 45°", g(flip=True, angle=45)),
            _VariantSpec("Phóng to ×1.4", g(scale=1.4)), _VariantSpec("Thu nhỏ ×0.6", g(scale=0.6)),
            _VariantSpec("Dịch trái-lên", g(tx=-0.12 * w, ty=-0.12 * h)),
            _VariantSpec("Phối cảnh", g(persp=random_persp(w, h, max(self.aug.persp_strength, 0.06), rng))),
            _VariantSpec("Mờ Gaussian", None, [("gauss_blur", {"sigma": 1.5})]),
            _VariantSpec("Mờ chuyển động", None, [("motion_blur", {"length": 15, "angle": 20})]),
            _VariantSpec("Thiếu sáng", None, [("low_light", {"factor": 0.4})]),
            _VariantSpec("Tăng sáng / tương phản", None, [("brightness", {"alpha": 1.4, "beta": 0.08})]),
            _VariantSpec("Gamma 0.7", None, [("gamma", {"gamma": 0.7})]),
            _VariantSpec("Nhiễu", None, [("noise", {"sigma": 0.07})]),
            _VariantSpec("Nén JPEG (q=20)", None, [("jpeg", {"quality": 20})]),
            _VariantSpec("Che khuất (cutout)", None, [("cutout", {"n": 2})]),
            _VariantSpec("Lệch màu", None, [("color_gain", {"gains": [1.1, 0.95, 0.9]})]),
        ]

    def make_variants(self, rec: Record, n_random: int = 6, seed: int = 0) -> List[Sample]:
        """Toàn bộ biến thể của MỘT ảnh: bản gốc + từng phép riêng lẻ + n_random biến thể ngẫu nhiên kết hợp.
        Sinh trong bộ nhớ, không ghi đĩa. Cùng seed -> cùng kết quả."""
        rng = random.Random(seed)
        img = self.read_image(rec)
        out = []
        s = self._warp(rec, img, None)
        s.name, s.desc = "Gốc (letterbox)", "chưa augmentation"
        out.append(s)
        for sp in self._variant_specs(rng):
            s = self._warp(rec, img, sp.G)
            s = self._apply_ops(s, sp.ops, rng)
            s.name, s.desc = sp.name, sp.name
            out.append(s)
        for i in range(n_random):
            s = self.train_sample(rec, rng, img)
            s.name = f"Ngẫu nhiên #{i + 1}"
            out.append(s)
        return out


# ----------------------------------------------------------------------------- vẽ (dùng cho kiểm tra)
_COLS = [(255, 60, 60), (255, 165, 0), (255, 255, 0), (0, 255, 0), (0, 255, 255), (255, 0, 255), (80, 80, 255)]  # RGB


def draw_keypoints(img_rgb: np.ndarray, kp: np.ndarray, valid: np.ndarray, scale: float = 1.0,
                   radius: int = 5) -> np.ndarray:
    """Vẽ skeleton + 7 điểm lên bản sao của ảnh. Điểm không hợp lệ (ngoài khung) bị bỏ qua."""
    out = img_rgb.copy()
    p = (kp * scale)
    for i, j in SKELETON:
        if valid[i] and valid[j]:
            cv2.line(out, tuple(map(int, p[i])), tuple(map(int, p[j])), (255, 255, 255), 1, cv2.LINE_AA)
    for k in range(K):
        if valid[k]:
            cv2.circle(out, tuple(map(int, p[k])), radius, _COLS[k], -1, cv2.LINE_AA)
            cv2.circle(out, tuple(map(int, p[k])), radius, (0, 0, 0), 1, cv2.LINE_AA)
    return out