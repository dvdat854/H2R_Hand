"""Mạng dự đoán heatmap 7 keypoint (ResNet + 3 lớp deconv, kiểu SimpleBaseline) và lưu/nạp checkpoint."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

from config import Config
from data_pipeline import K


class HandNet(nn.Module):
    """ảnh (B,3,H,W) -> heatmap (B,K,H/4,W/4)"""

    def __init__(self, backbone: str = "resnet34", pretrained: bool = True):
        super().__init__()
        if backbone not in ("resnet18", "resnet34", "resnet50"):
            raise ValueError("backbone phải là resnet18 | resnet34 | resnet50")
        net = getattr(torchvision.models, backbone)(weights="DEFAULT" if pretrained else None)
        self.body = nn.Sequential(*list(net.children())[:-2])
        c = 512 if backbone in ("resnet18", "resnet34") else 2048
        layers = []
        for _ in range(3):                                   # 32 -> 4
            layers += [nn.ConvTranspose2d(c, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True)]
            c = 256
        self.up = nn.Sequential(*layers)
        self.head = nn.Conv2d(256, K, 1)

    def forward(self, x):
        return self.head(self.up(self.body(x)))


def build_model(cfg: Config, pretrained: bool | None = None) -> HandNet:
    return HandNet(cfg.backbone, cfg.pretrained if pretrained is None else pretrained)


def _torch_load(path, device):
    """File do chính chương trình tạo ra nên tin cậy được -> cho phép nạp đầy đủ (optimizer, ...)."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:                                         # torch cũ không có tham số weights_only
        return torch.load(path, map_location=device)


def save_checkpoint(path, model: nn.Module, cfg: Config, **extra) -> None:
    torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(), **extra}, path)


def load_checkpoint(path, device="cpu"):
    """Trả về (model ở chế độ eval, cfg lưu trong checkpoint, dict checkpoint)."""
    ck = _torch_load(path, device)
    cfg = Config.from_dict(ck["cfg"])
    model = build_model(cfg, pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), cfg, ck


def load_raw(path, device="cpu") -> dict:
    return _torch_load(path, device)