"""Loss cho heatmap."""
from __future__ import annotations

import torch


def heatmap_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                 fg_weight: float = 10.0, ohkm_k: int = 0) -> torch.Tensor:
    """MSE giữa heatmap dự đoán và heatmap đích, có hai điều chỉnh:

    - Trọng số vùng tiền cảnh: pixel gần điểm thật được nhân thêm (1 + fg_weight * target), vì heatmap rất thưa
      (đa số pixel bằng 0) nên MSE thường sẽ bị "dự đoán toàn 0" thống trị.
    - Mặt nạ `valid` (B,K): điểm nằm ngoài khung không có heatmap nên không đóng góp loss.
    - ohkm_k > 0: mỗi ảnh chỉ lấy k điểm có loss lớn nhất (online hard keypoint mining).
    pred, target: (B,K,H,W); valid: (B,K) float 0/1.
    """
    w = 1.0 + fg_weight * target
    per = (((pred.float() - target) ** 2) * w).mean(dim=(2, 3)) * valid        # (B,K)
    if ohkm_k and ohkm_k < per.shape[1]:
        top, _ = per.topk(ohkm_k, dim=1)
        denom = valid.sum(dim=1).clamp(max=ohkm_k).sum().clamp(min=1)
        return top.sum() / denom
    return per.sum() / valid.sum().clamp(min=1)