"""Tiện ích nhỏ không phụ thuộc nặng: đặt seed, bộ lọc làm mượt theo thời gian, đo thời gian."""
from __future__ import annotations

import math
import random
import time

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


class OneEuroFilter:
    """Bộ lọc One Euro (Casiez et al. 2012) cho mảng toạ độ bất kỳ hình dạng.
    Đứng yên thì lọc mạnh (hết rung); chuyển động nhanh thì lọc nhẹ (ít trễ) -> hợp điều khiển robot.
      min_cutoff: nhỏ hơn = mượt hơn khi đứng yên.   beta: lớn hơn = bám nhanh hơn khi chuyển động."""

    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.05, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x_prev = self.dx_prev = self.t_prev = None

    def __call__(self, x: np.ndarray, t: float | None = None) -> np.ndarray:
        x = np.asarray(x, np.float64)
        t = time.time() if t is None else t
        if self.x_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self.t_prev, 1e-6)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


class EmaFilter:
    def __init__(self, alpha: float = 0.5):
        self.alpha, self.prev = alpha, None

    def reset(self):
        self.prev = None

    def __call__(self, x, t=None):
        x = np.asarray(x, np.float64)
        self.prev = x if self.prev is None else self.alpha * x + (1 - self.alpha) * self.prev
        return self.prev


def make_filter(kind: str, cfg):
    if kind == "oneeuro":
        return OneEuroFilter(cfg.oneeuro_min_cutoff, cfg.oneeuro_beta)
    if kind == "ema":
        return EmaFilter(cfg.ema_alpha)
    return None


class FpsMeter:
    def __init__(self, smooth: float = 0.9):
        self.smooth, self.fps, self.t = smooth, 0.0, time.time()

    def tick(self) -> float:
        now = time.time()
        inst = 1.0 / max(now - self.t, 1e-6)
        self.fps = inst if self.fps == 0 else self.smooth * self.fps + (1 - self.smooth) * inst
        self.t = now
        return self.fps