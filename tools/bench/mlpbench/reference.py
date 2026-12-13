"""Float32 reference forward pass and activation functions."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .netgen import FloatNet

_erf = np.vectorize(math.erf, otypes=[np.float64])

ACTIVATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "relu": lambda x: np.maximum(x, 0.0),
    "gelu": lambda x: 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0))),
    "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
    "tanh": np.tanh,
}


def forward_f32(net: FloatNet, activation: str, x: np.ndarray) -> np.ndarray:
    act = ACTIVATIONS[activation]
    h = np.asarray(x, dtype=np.float32)
    last = len(net.weights) - 1
    for i, (w, b) in enumerate(zip(net.weights, net.biases)):
        h = (h @ w.T + b).astype(np.float32)
        if i != last:
            h = act(h.astype(np.float64)).astype(np.float32)
    return h
