"""Deterministic float network and input generation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import BenchConfig


@dataclass
class FloatNet:
    hidden: int
    weights: list[np.ndarray]
    biases: list[np.ndarray]


def make_net(cfg: BenchConfig, hidden: int) -> FloatNet:
    rng = np.random.default_rng(cfg.seed + hidden)
    dims = [cfg.n_in, hidden, hidden, cfg.n_out]
    ws, bs = [], []
    for fan_in, fan_out in zip(dims[:-1], dims[1:]):
        bound = 1.0 / np.sqrt(fan_in)
        ws.append(rng.uniform(-bound, bound, (fan_out, fan_in)).astype(np.float32))
        bs.append(rng.uniform(-bound, bound, fan_out).astype(np.float32))
    return FloatNet(hidden, ws, bs)


def make_inputs(cfg: BenchConfig) -> np.ndarray:
    rng = np.random.default_rng(cfg.seed)
    return rng.standard_normal((cfg.n_inputs, cfg.n_in)).astype(np.float32)
