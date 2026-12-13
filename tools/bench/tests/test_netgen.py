import dataclasses
from pathlib import Path

import numpy as np
import pytest

from mlpbench.config import load_config
from mlpbench.netgen import make_inputs, make_net
from mlpbench.reference import ACTIVATIONS, forward_f32

CFG = Path(__file__).resolve().parents[1] / "bench.toml"


@pytest.fixture
def cfg():
    return load_config(CFG)


def test_init_bounds(cfg):
    net = make_net(cfg, 128)
    assert [w.shape for w in net.weights] == [(128, 32), (128, 128), (8, 128)]
    assert np.abs(net.weights[0]).max() <= 1 / np.sqrt(32)
    assert np.abs(net.weights[1]).max() <= 1 / np.sqrt(128)
    assert all(w.dtype == np.float32 for w in net.weights + net.biases)


def test_make_net_deterministic(cfg):
    a, b = make_net(cfg, 64), make_net(cfg, 64)
    for x, y in zip(a.weights + a.biases, b.weights + b.biases):
        assert np.array_equal(x, y)
    c = make_net(dataclasses.replace(cfg, seed=cfg.seed + 1), 64)
    assert not np.array_equal(a.weights[0], c.weights[0])


def test_activation_values():
    one, zero = np.array([1.0]), np.array([0.0])
    assert ACTIVATIONS["gelu"](one)[0] == pytest.approx(0.8413447461, abs=1e-9)
    assert ACTIVATIONS["sigmoid"](zero)[0] == 0.5
    assert ACTIVATIONS["tanh"](one)[0] == pytest.approx(0.7615941560, abs=1e-9)
    assert ACTIVATIONS["relu"](np.array([-1.0]))[0] == 0


def test_forward_shape(cfg):
    x = make_inputs(cfg)
    assert x.shape == (256, 32) and x.dtype == np.float32
    y = forward_f32(make_net(cfg, 64), "gelu", x)
    assert y.shape == (256, 8) and y.dtype == np.float32
