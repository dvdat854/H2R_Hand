"""Toàn bộ cấu hình ở MỘT chỗ. Sửa giá trị mặc định ngay trong file này, hoặc ghi đè khi chạy:

    python train.py --name thu1 --set epochs=80 aug.p_flip=0 batch_size=16

Cấu hình được lưu kèm checkpoint (best.pt) và config.json nên evaluate / predict_live tự biết kích thước ảnh,
backbone... mà không cần nhập lại.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Tuple

from data_pipeline import AugConfig


def project_root() -> Path:
    """Thư mục gốc dự án (vd ...\\H2R_Hand\\git): biến môi trường H2R_ROOT nếu có; nếu không thì thư mục tổ tiên đầu tiên
    của file này có .git hoặc có thư mục data. Mọi đường dẫn mặc định bên dưới tính từ đây, KHÔNG phụ thuộc nơi bạn gõ lệnh."""
    env = os.environ.get("H2R_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve().parent
    for p in (here, *here.parents):
        if (p / ".git").exists() or (p / "data").is_dir():
            return p
    return here.parent


ROOT = project_root()
DATA = ROOT / "data"
PROJ = next((p for p in Path(__file__).resolve().parents if p.name == "H2R_Hand"), ROOT.parent)   # thư mục dự án H2R_Hand
LOCAL = PROJ / "local"                                                                        # nơi chứa mọi thứ sinh ra (không đưa lên Git/Drive)
# các trường đường dẫn LUÔN lấy theo máy hiện tại, không lấy từ checkpoint/config.json của máy khác
PATH_FIELDS = ("json_path", "img_dir", "runs_dir", "out_dir", "exclude_file", "deploy_dir")


@dataclass
class Config:
    # ------------------------------------------------------------ đường dẫn  (SỬA CHO ĐÚNG MÁY CỦA BẠN)
    json_path: str = str(DATA / "coco_keypoint" / "person_keypoints_default.json")   # nhãn COCO từ CVAT
    img_dir: str = str(PROJ / "driver" / "IMG")                       # thư mục ảnh
    exclude_file: str = str(DATA / "exclude.txt")      # danh sách ảnh hỏng cần loại (tạo bằng check_images.py); không có file = không loại
    deploy_dir: str = str(DATA / "runs")   # train xong tự chép bản gọn (best.pt fp16 + file nhỏ) vào <deploy_dir>/<name>/ ; đặt "" để tắt
    deploy_fp16: bool = True               # bản gọn lưu float16 (~49 MB thay vì 97 MB)
    runs_dir: str = str(LOCAL / "runs")    # mỗi lần chạy lưu vào runs/<name>/
    out_dir: str = str(LOCAL / "out")      # kết quả các công cụ phụ: image_quality.csv, exclude_suggested.txt, scan_out, so_sanh.mp4, pred_out, ảnh chụp...
    name: str = "exp1"

    # ------------------------------------------------------------ dữ liệu
    in_w: int = 640                        # kích thước ảnh đưa vào mạng (chia hết cho 32)
    in_h: int = 352
    stride: int = 4                        # heatmap nhỏ hơn ảnh đầu vào 4 lần
    sigma: float = 2.0                     # độ rộng Gaussian của heatmap (đơn vị: ô heatmap)
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15)   # train / val / test
    group_size: int = 20                   # mỗi nhóm = 20 frame liên tiếp (gồm cả 2 camera)
    gap: int = 2                           # bỏ 2 frame sát biên giữa các tập
    split_seed: int = 0                    # đổi số này để có cách chia khác
    hard_w: float = 2.0                    # lấy mẫu tay occluded/invisible nhiều gấp 2
    aug: AugConfig = field(default_factory=AugConfig)

    # ------------------------------------------------------------ mô hình
    backbone: str = "resnet34"             # resnet18 | resnet34 | resnet50
    pretrained: bool = True

    # ------------------------------------------------------------ huấn luyện
    epochs: int = 60
    batch_size: int = 24
    lr: float = 1e-3
    weight_decay: float = 1e-4
    workers: int = 4                       # số tiến trình đọc/biến đổi ảnh; Windows lỗi thì đặt 0
    ema_decay: float = 0.998
    fg_weight: float = 10.0                # nhấn mạnh vùng quanh điểm trong loss
    ohkm_k: int = 0                        # >0: chỉ tính loss của k điểm khó nhất mỗi ảnh (0 = tắt)
    amp: bool = True                       # tính toán nửa độ chính xác trên GPU
    patience: int = 20                     # dừng sớm nếu val không cải thiện sau ngần ấy epoch
    seed: int = 0
    debug_n: int = 0                       # >0: mỗi tập chỉ lấy ngần ấy ảnh (chạy thử nhanh)

    # ------------------------------------------------------------ đánh giá
    exclude_vis: Tuple[str, ...] = ("invisible",)   # nhóm không tính vào chỉ số đạt/không đạt (tay bị cắt)
    gross_frac: float = 0.25               # điểm lệch quá 25% kích thước tay = "lệch xa"
    swap_own_frac: float = 0.15            # nhầm ngón: đầu ngón sai > 15% kích thước tay ...
    swap_margin: float = 0.6               # ... và gần nhãn của ngón khác hơn (khoảng cách < 0.6 × sai số của chính nó)
    # Ngưỡng "đạt" TẠM THỜI - hãy chỉnh sau khi có số của mốc so sánh đầu tiên
    accept_pck10: float = 0.90             # tỉ lệ điểm sai < 10% kích thước tay
    accept_gross_img: float = 0.05         # tỉ lệ ảnh có ít nhất 1 điểm lệch xa
    accept_swap_img: float = 0.03          # tỉ lệ ảnh có ít nhất 1 ngón bị nhầm
    accept_fps: float = 20.0               # tốc độ tối thiểu cho điều khiển robot

    # ------------------------------------------------------------ dự đoán trực tiếp
    cam: int = 0
    cam_w: int = 1280
    cam_h: int = 720
    conf_thr: float = 0.3                  # conf thấp hơn: coi là không chắc chắn
    smooth: str = "oneeuro"                # oneeuro | ema | none
    oneeuro_min_cutoff: float = 1.5        # nhỏ hơn = mượt hơn nhưng trễ hơn
    oneeuro_beta: float = 0.05             # lớn hơn = bám nhanh hơn khi tay chuyển động nhanh
    ema_alpha: float = 0.5

    # ------------------------------------------------------------ tiện ích
    @property
    def run_dir(self) -> Path:
        return Path(self.runs_dir) / self.name

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        cfg = cls()
        _fill(cfg, {k: v for k, v in d.items() if k not in PATH_FIELDS})   # đường dẫn: dùng mặc định của máy này
        return cfg

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "Config":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def apply_overrides(self, items) -> "Config":
        """items: ['epochs=80', 'aug.p_flip=0.2', 'ratios=[0.8,0.1,0.1]', ...]"""
        for it in items or []:
            if "=" not in it:
                raise ValueError(f"Ghi đè phải có dạng khoá=giá_trị, nhận được: {it!r}")
            key, raw = it.split("=", 1)
            obj = self
            *path, last = key.strip().split(".")
            for p in path:
                obj = getattr(obj, p)
            if not hasattr(obj, last):
                raise KeyError(f"Không có tham số {key!r} trong cấu hình")
            cur = getattr(obj, last)
            try:
                val = json.loads(raw)
            except json.JSONDecodeError:
                val = raw                                   # chuỗi không có nháy, vd resnet18
            if isinstance(cur, tuple) and isinstance(val, list):
                val = tuple(val)
            if isinstance(cur, bool) and not isinstance(val, bool):
                raise ValueError(f"{key} phải là true/false")
            if isinstance(cur, float) and isinstance(val, int) and not isinstance(val, bool):
                val = float(val)
            setattr(obj, last, val)
        return self


def out_path(*parts) -> str:
    """Đường dẫn trong Config().out_dir (tự tạo thư mục cha). Ví dụ out_path("scan_out") -> ...\\local\\out\\scan_out"""
    p = Path(Config().out_dir).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


def _fill(obj, d: dict) -> None:
    """Gán đệ quy từ dict; khoá lạ (do phiên bản cũ/mới) bị bỏ qua; list -> tuple nếu giá trị gốc là tuple."""
    for f in fields(obj):
        if f.name not in d:
            continue
        cur, new = getattr(obj, f.name), d[f.name]
        if is_dataclass(cur) and isinstance(new, dict):
            _fill(cur, new)
        else:
            setattr(obj, f.name, tuple(new) if isinstance(cur, tuple) and isinstance(new, list) else new)


if __name__ == "__main__":                # python config.py -> in cấu hình hiện tại
    print(json.dumps(Config().to_dict(), indent=2, ensure_ascii=False))