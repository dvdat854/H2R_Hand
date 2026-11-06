"""Lớp bọc PyTorch cho HandDataPipeline: Dataset + DataLoader (ảnh augmentation sinh ngay lúc lấy mẫu, không lưu đĩa)."""
from __future__ import annotations

import random
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from config import Config
from data_pipeline import HandDataPipeline, Record


class HandTorchDataset(Dataset):
    """train=True : mỗi lần lấy ra là một biến thể ngẫu nhiên khác nhau của cùng một ảnh gốc.
       train=False: chỉ letterbox (dùng cho val/test); trả kèm toạ độ gốc để tính sai số trên ảnh 1280x720."""

    def __init__(self, pipe: HandDataPipeline, records: List[Record], train: bool):
        self.pipe, self.recs, self.train = pipe, list(records), train

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, i: int):
        rec = self.recs[i]
        s = self.pipe.train_sample(rec) if self.train else self.pipe.eval_sample(rec)
        x, hm, valid = self.pipe.to_arrays(s)
        scale = float(self.pipe.base_matrix(rec)[0, 0])        # ảnh gốc -> ảnh đầu vào
        return (torch.from_numpy(x), torch.from_numpy(hm), torch.from_numpy(valid),
                torch.from_numpy(rec.kp.copy()), torch.tensor(rec.size, dtype=torch.float32),
                torch.tensor(scale, dtype=torch.float32), i)


def limit_records(splits: Dict[str, List[Record]], n: int, seed: int = 0) -> Dict[str, List[Record]]:
    """Chế độ chạy thử nhanh: mỗi tập chỉ giữ n ảnh."""
    rng = random.Random(seed)
    return {k: (rng.sample(v, n) if len(v) > n else list(v)) for k, v in splits.items()}


def make_loaders(cfg: Config, pipe: HandDataPipeline, splits: Dict[str, List[Record]]):
    """Trả về (dl_train, dl_val, dl_test). Train dùng lấy mẫu có trọng số: ảnh toàn điểm ngoài khung có trọng số 0,
    tay occluded/invisible nhiều gấp cfg.hard_w."""
    pin = torch.cuda.is_available()
    kw_eval = dict(num_workers=cfg.workers, pin_memory=pin)                      # val/test: không giữ worker thường trực
    kw = dict(kw_eval, persistent_workers=cfg.workers > 0)                       # train: giữ worker để khỏi khởi động lại mỗi epoch
    tr = splits["train"]
    w = pipe.sampling_weights(tr, cfg.hard_w)
    n_use = sum(x > 0 for x in w)
    if n_use == 0:
        raise RuntimeError("Tập train không có ảnh nào dùng được")
    bs = min(cfg.batch_size, n_use)
    sampler = WeightedRandomSampler(w, num_samples=n_use, replacement=True)
    dl_tr = DataLoader(HandTorchDataset(pipe, tr, True), batch_size=bs, sampler=sampler, drop_last=True, **kw)
    ebs = max(1, min(cfg.batch_size, 32))
    dl_va = DataLoader(HandTorchDataset(pipe, splits["val"], False), batch_size=ebs, shuffle=False, **kw_eval)
    dl_te = DataLoader(HandTorchDataset(pipe, splits["test"], False), batch_size=ebs, shuffle=False, **kw_eval)
    return dl_tr, dl_va, dl_te