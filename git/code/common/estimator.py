"""Bộ dự đoán dùng được ở mọi nơi (webcam, đánh giá FPS, chương trình điều khiển robot) - không cần file JSON/ảnh huấn luyện.

    from estimator import HandPoseEstimator
    est = HandPoseEstimator("runs/exp1/best.pt")
    pts, conf = est.predict(frame_bgr)      # pts: (7,2) toạ độ pixel trên chính frame đưa vào; conf: (7,)
    # thứ tự: thumb, index, middle, ring, pinky, palm, wrist
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch

from data_pipeline import MEAN, STD
from metrics import decode_heatmaps
from model import load_checkpoint


class HandPoseEstimator:
    def __init__(self, ckpt: str, device: Optional[str] = None, fp16: bool = True):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.backends.cudnn.benchmark = True
        self.model, self.cfg, _ = load_checkpoint(ckpt, self.dev)
        self.in_w, self.in_h, self.stride = self.cfg.in_w, self.cfg.in_h, self.cfg.stride
        self.use_amp = bool(fp16 and self.dev.type == "cuda")

    @torch.no_grad()
    def predict(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, w = frame_bgr.shape[:2]
        s = min(self.in_w / w, self.in_h / h)                       # letterbox y như lúc huấn luyện
        M = np.array([[s, 0, 0], [0, s, 0]], np.float32)
        img = cv2.warpAffine(frame_bgr, M, (self.in_w, self.in_h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())[None].to(self.dev)
        with torch.autocast(device_type=self.dev.type, enabled=self.use_amp):
            out = self.model(x)
        pts, conf = decode_heatmaps(out.float().cpu().numpy(), self.stride)
        return pts[0] / s, conf[0]