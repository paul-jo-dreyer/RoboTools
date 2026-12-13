from pathlib import Path

import numpy as np
import pytest

from mlpbench.config import load_config
from mlpbench.netgen import make_inputs, make_net
from mlpbench.quantize import (
    QuantLayer,
    QuantNet,
    error_stats,
    forward_i8,
    quantize_input,
    quantize_multiplier,
    quantize_net,
    requantize,
)
from mlpbench.reference import forward_f32

CFG = Path(__file__).resolve().parents[1] / "bench.toml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CFG)


def qm(r):
    return quantize_multiplier(r)


def rq(acc, r):
    m, s = qm(r)
    return int(requantize(np.array([acc], dtype=np.int64), m, s)[0])


@pytest.mark.parametrize("real", [0.0003, 0.02, 0.5, 0.99])
def test_quantize_multiplier_roundtrip(real):
    mult, shift = quantize_multiplier(real)
    assert 2**30 <= mult < 2**31
    assert mult * 2.0 ** (shift - 31) == pytest.approx(real, rel=1e-6)


def test_quantize_multiplier_known():
    assert quantize_multiplier(0.5) == (2**30, 0)
    assert quantize_multiplier(0.25) == (2**30, -1)
    assert quantize_multiplier(0.0) == (0, 0)


def test_requantize_matches_known_vectors():
    # Controller ruling R2.
    assert rq(1000, 0.25) == 250
    assert rq(6, 0.25) == 2
    assert rq(-6, 0.25) == -2
    assert rq(2**30, 0.5) == 2**29


def _requant_cmsis_scalar(val: int, mult: int, shift: int) -> int:
    """Independent scalar model of CMSIS-NN arm_nn_requantize (no single rounding):
    arm_nn_doubling_high_mult_no_sat (constant nudge 1<<30, arithmetic >> 31)
    then arm_nn_divide_by_power_of_two."""
    left, right = max(shift, 0), max(-shift, 0)
    v = val * (1 << left)
    assert -(2**31) <= v < 2**31
    hm = (v * mult + (1 << 30)) >> 31  # Python >> on ints is arithmetic (floor)
    mask = (1 << right) - 1
    rem = hm & mask
    res = hm >> right
    thr = (mask >> 1) + (1 if res < 0 else 0)
    return res + (1 if rem > thr else 0)


def test_requantize_matches_cmsis_model_random():
    rng = np.random.default_rng(0)
    acc = rng.integers(-(2**24), 2**24, 4000, dtype=np.int64)
    acc[:8] = [0, 1, -1, 2**24 - 1, -(2**24), 6, -6, 7]
    reals = rng.uniform(1e-5, 0.999, 4000)
    mults = np.empty(4000, dtype=np.int64)
    shifts = np.empty(4000, dtype=np.int64)
    for i, r in enumerate(reals):
        mults[i], shifts[i] = quantize_multiplier(float(r))
    got = requantize(acc, mults, shifts)
    want = [_requant_cmsis_scalar(int(a), int(m), int(s))
            for a, m, s in zip(acc, mults, shifts)]
    assert got.tolist() == want


def test_requantize_left_shift():
    m, s = qm(3.0)  # > 1 -> positive shift
    assert s == 2
    assert int(requantize(np.array([100], dtype=np.int64), m, s)[0]) == 300


def _dummy_net(in_scale: float, in_zp: int) -> QuantNet:
    layer = QuantLayer(w=np.zeros((1, 1), np.int8), bias=np.zeros(1, np.int32),
                       mult=np.zeros(1, np.int32), shift=np.zeros(1, np.int32),
                       in_zp=in_zp, out_zp=0, act_min=-128, act_max=127,
                       lut=None, lut_out_scale=0.0, lut_out_zp=0)
    return QuantNet(hidden=1, layers=[layer], in_scale=in_scale, in_zp=in_zp,
                    out_scale=1.0, out_zp=0)


def test_input_quantize_rounding():
    zp = 5
    qnet = _dummy_net(0.5, zp)  # inv_scale = 2.0 exactly
    assert qnet.in_inv_scale == np.float32(2.0)
    q = quantize_input(qnet, np.array([1.25, -1.25, 0.25, -0.25, 1000.0, -1000.0],
                                      dtype=np.float32))
    assert q.dtype == np.int8
    assert q.tolist() == [3 + zp, -3 + zp, 1 + zp, -1 + zp, 127, -128]


def test_input_inv_scale_is_float32_reciprocal(cfg):
    qnet = quantize_net(make_net(cfg, 64), "gelu", make_inputs(cfg), cfg.per_channel)
    assert qnet.in_inv_scale == float(np.float32(1.0 / qnet.in_scale))
    assert qnet.in_scale == float(np.float32(qnet.in_scale))
    assert qnet.out_scale == float(np.float32(qnet.out_scale))


def test_relu_uses_clamp_not_lut(cfg):
    qnet = quantize_net(make_net(cfg, 64), "relu", make_inputs(cfg), cfg.per_channel)
    for layer in qnet.layers[:2]:
        assert layer.lut is None
        assert layer.act_min == layer.out_zp
        assert layer.act_max == 127


@pytest.mark.parametrize("act", ["gelu", "sigmoid", "tanh"])
def test_lut_layer_structure(cfg, act):
    qnet = quantize_net(make_net(cfg, 64), act, make_inputs(cfg), cfg.per_channel)
    l0, l1, l2 = qnet.layers
    assert l0.in_zp == qnet.in_zp
    for layer in (l0, l1):
        assert layer.lut is not None and layer.lut.shape == (256,)
        assert layer.lut.dtype == np.int8
        assert (layer.act_min, layer.act_max) == (-128, 127)
    assert l1.in_zp == l0.lut_out_zp
    assert l2.in_zp == l1.lut_out_zp
    assert l2.lut is None and (l2.act_min, l2.act_max) == (-128, 127)
    assert l2.out_zp == qnet.out_zp


def test_layer_dtypes_and_per_channel(cfg):
    net, x = make_net(cfg, 64), make_inputs(cfg)
    qpc = quantize_net(net, "relu", x, per_channel=True)
    qpt = quantize_net(net, "relu", x, per_channel=False)
    for layer in qpc.layers + qpt.layers:
        assert layer.w.dtype == np.int8 and layer.bias.dtype == np.int32
        assert layer.mult.dtype == np.int32 and layer.shift.dtype == np.int32
        assert layer.mult.shape == layer.shift.shape == layer.bias.shape
        assert layer.w.min() >= -127
    for layer in qpt.layers:
        assert len(set(layer.mult.tolist())) == 1
        assert len(set(layer.shift.tolist())) == 1
    assert len(set(qpc.layers[0].mult.tolist())) > 1
    assert qpc.layers[1].in_zp == qpc.layers[0].out_zp


@pytest.mark.parametrize("hidden", [64, 128, 256])
@pytest.mark.parametrize("act", ["relu", "gelu", "sigmoid", "tanh"])
def test_i8_accuracy(cfg, hidden, act):
    net, x = make_net(cfg, hidden), make_inputs(cfg)
    qnet = quantize_net(net, act, x, cfg.per_channel)
    y_i8, q = forward_i8(qnet, x)
    assert y_i8.dtype == np.float32 and q.dtype == np.int8
    assert y_i8.shape == q.shape == (256, cfg.n_out)
    stats = error_stats(y_i8, forward_f32(net, act, x))
    assert stats["rel_rms"] < 0.05, stats


def test_forward_i8_deterministic(cfg):
    net, x = make_net(cfg, 128), make_inputs(cfg)
    a = forward_i8(quantize_net(net, "gelu", x, cfg.per_channel), x)[1]
    b = forward_i8(quantize_net(net, "gelu", x, cfg.per_channel), x)[1]
    assert np.array_equal(a, b)


def test_forward_i8_single_vector_matches_batch(cfg):
    net, x = make_net(cfg, 64), make_inputs(cfg)
    qnet = quantize_net(net, "tanh", x, cfg.per_channel)
    _, qb = forward_i8(qnet, x)
    _, q3 = forward_i8(qnet, x[3])
    assert np.array_equal(qb[3], q3)


def test_error_stats():
    s = error_stats(np.array([1.0, 2.0], np.float32), np.array([1.0, 1.0], np.float32))
    assert s["max_abs"] == pytest.approx(1.0)
    assert s["rel_rms"] == pytest.approx(np.sqrt(0.5) / 1.0)
