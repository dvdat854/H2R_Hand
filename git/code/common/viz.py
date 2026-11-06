"""Vẽ so sánh nhãn (xanh) và dự đoán (đỏ) lên ảnh - dùng cho evaluate.py và audit_labels.py."""
from __future__ import annotations

import cv2
import numpy as np

from data_pipeline import K, KEYPOINT_NAMES, SKELETON


def draw_pred_vs_gt(img_bgr: np.ndarray, P: np.ndarray, G: np.ndarray, V: np.ndarray, header: str = "") -> np.ndarray:
    img = img_bgr.copy()
    for (i, j) in SKELETON:
        cv2.line(img, tuple(map(int, G[i])), tuple(map(int, G[j])), (0, 200, 0), 2)
        cv2.line(img, tuple(map(int, P[i])), tuple(map(int, P[j])), (0, 0, 255), 2)
    for k in range(K):
        g, p = tuple(map(int, G[k])), tuple(map(int, P[k]))
        cv2.circle(img, g, 8, (0, 200, 0), -1 if V[k] else 2)
        cv2.circle(img, p, 7, (0, 0, 255), -1)
        if V[k]:
            cv2.line(img, g, p, (0, 255, 255), 1)
        cv2.putText(img, KEYPOINT_NAMES[k][:2], (g[0] + 9, g[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
    cv2.putText(img, (header + "  " if header else "") + "XANH=nhan  DO=du doan", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
    return img