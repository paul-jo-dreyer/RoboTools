"""int8 quantization and the bit-exact int8 reference forward pass.

The integer semantics here are the contract that the C++ int8 kernels
(portable and CMSIS-NN) must reproduce bit for bit:

    acc[o] = bias[o] + sum_i w[o,i] * (x[i] - in_zp)              # int32
    pre[o] = requantize(acc[o], mult[o], shift[o]) + out_zp
    pre[o] = clamp(pre[o], act_min, act_max)                      # relu: act_min = out_zp
    out[o] = lut[pre[o] + 128] if lut is not None else pre[o]

`requantize` is TFLite's MultiplyByQuantizedMultiplier, which equals CMSIS-NN's
`arm_nn_requantize` built without CMSIS_NN_USE_SINGLE_ROUNDING.

Input quantization:  q = clamp(round_half_away(float32(x) * float32(inv_scale)) + zp)
(C side: `roundf(x * inv_scale)` in float).  Output: y = float32(q - zp) * float32(scale).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .netgen import FloatNet
from .reference import ACTIVATIONS

INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1
Q_MIN, Q_MAX = -128, 127


# ---------------------------------------------------------------- primitives

def round_half_away(x) -> np.ndarray:
    """Round half away from zero (C `round`/`roundf`), exact in float64."""
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def quantize_multiplier(real: float) -> tuple[int, int]:
    """TFLite QuantizeMultiplier: real ~= mult * 2**(shift - 31), mult in [2**30, 2**31).

    shift > 0 means left shift. real == 0 gives (0, 0).
    """
    if real == 0.0:
        return 0, 0
    if real < 0.0:
        raise ValueError("multiplier must be non-negative")
    m, exponent = math.frexp(real)
    q = round(m * 2**31)  # m * 2**31 is exact in float64; tie cannot happen.
    if q == 2**31:
        q //= 2
        exponent += 1
    if exponent < -31:  # too small to represent: flush to zero (as TFLite)
        return 0, 0
    if exponent > 30:
        raise ValueError(f"multiplier {real} too large")
    return int(q), int(exponent)


def _trunc_div_pow2(x: np.ndarray, n: int) -> np.ndarray:
    """C integer division x / 2**n (truncates toward zero) on int64."""
    return np.where(x >= 0, x >> n, -((-x) >> n))


def requantize(acc, mult, shift) -> np.ndarray:
    """MultiplyByQuantizedMultiplier, vectorized; mult/shift may be per-channel
    arrays broadcasting along the last axis of `acc`.

    1. x = acc * 2**max(shift, 0)                (int32 in C; asserted in range)
    2. SaturatingRoundingDoublingHighMul(x, mult):
         p = x * mult; nudge = 2**30 if p >= 0 else 1 - 2**30
         r = (p + nudge) / 2**31  truncating toward zero
    3. RoundingDivideByPOT(r, max(-shift, 0)):
         mask = 2**e - 1; rem = r & mask; thr = (mask >> 1) + (r < 0)
         r >> e + (rem > thr)
    """
    acc = np.asarray(acc, dtype=np.int64)
    mult = np.asarray(mult, dtype=np.int64)
    shift = np.asarray(shift, dtype=np.int64)
    left = np.maximum(shift, 0)
    right = np.maximum(-shift, 0)

    x = acc << left
    if x.size and (x.min() < INT32_MIN or x.max() > INT32_MAX):
        raise OverflowError("requantize input overflows int32 after left shift")

    p = x * mult
    # Saturation case of SRDHM (a == b == INT32_MIN) cannot occur: mult >= 0.
    nudge = np.where(p >= 0, np.int64(1 << 30), np.int64(1 - (1 << 30)))
    hi = _trunc_div_pow2(p + nudge, 31)

    mask = (np.int64(1) << right) - 1
    rem = hi & mask
    thr = (mask >> 1) + (hi < 0).astype(np.int64)
    return (hi >> right) + (rem > thr).astype(np.int64)


def _asym_params(lo: float, hi: float) -> tuple[float, int]:
    """Asymmetric int8 params for [lo, hi] (forced to include 0).

    scale = (max - min) / 255, rounded to float32; zp = round(-128 - min/scale).
    """
    lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
    scale = (hi - lo) / 255.0
    if scale == 0.0:
        scale = 1.0
    scale = float(np.float32(scale))
    zp = int(round_half_away(Q_MIN - lo / scale))
    return scale, int(np.clip(zp, Q_MIN, Q_MAX))


# ---------------------------------------------------------------- containers

@dataclass
class QuantLayer:
    w: np.ndarray          # int8 (out, in), symmetric, zp 0
    bias: np.ndarray       # int32 (out,)
    mult: np.ndarray       # int32 (out,)
    shift: np.ndarray      # int32 (out,), > 0 = left shift
    in_zp: int
    out_zp: int            # zp of the dense (pre-activation / relu) output
    act_min: int
    act_max: int
    lut: np.ndarray | None  # int8 (256,), indexed by pre + 128
    lut_out_scale: float   # 0.0 when lut is None
    lut_out_zp: int        # 0 when lut is None


@dataclass
class QuantNet:
    hidden: int
    layers: list[QuantLayer]
    in_scale: float        # float32-representable
    in_zp: int
    out_scale: float       # float32-representable
    out_zp: int
    in_inv_scale: float | None = None  # float32(1 / in_scale); filled if None

    def __post_init__(self) -> None:
        if self.in_inv_scale is None:
            self.in_inv_scale = float(np.float32(1.0 / self.in_scale))


# ---------------------------------------------------------------- quantization

def quantize_net(net: FloatNet, activation: str, calib: np.ndarray,
                 per_channel: bool) -> QuantNet:
    act = ACTIVATIONS[activation]
    use_lut = activation != "relu"
    calib = np.asarray(calib, dtype=np.float32)

    in_scale, in_zp = _asym_params(calib.min(), calib.max())
    cur_scale, cur_zp = in_scale, in_zp

    h = calib
    layers: list[QuantLayer] = []
    last = len(net.weights) - 1
    out_scale = out_zp = None
    for k, (w, b) in enumerate(zip(net.weights, net.biases)):
        pre = (h @ w.T + b).astype(np.float32)
        hidden_layer = k != last
        post = act(pre.astype(np.float64)).astype(np.float32) if hidden_layer else pre

        # Dense output quantization range. relu is fused into the clamp, so its
        # output range is the post-relu range (TFLite convention) -> zp = -128.
        rng_src = post if (hidden_layer and not use_lut) else pre
        o_scale, o_zp = _asym_params(rng_src.min(), rng_src.max())

        # Symmetric int8 weights, per output channel or per tensor.
        w64 = w.astype(np.float64)
        absmax = np.abs(w64).max(axis=1) if per_channel else np.full(w.shape[0], np.abs(w64).max())
        w_scale = np.where(absmax > 0, absmax / 127.0, 1.0)
        wq = np.clip(round_half_away(w64 / w_scale[:, None]), -127, 127).astype(np.int8)

        bq = round_half_away(b.astype(np.float64) / (cur_scale * w_scale))
        if bq.min() < INT32_MIN or bq.max() > INT32_MAX:
            raise OverflowError("bias does not fit int32")

        eff = cur_scale * w_scale / o_scale
        ms = [quantize_multiplier(float(e)) for e in eff]
        mult = np.array([m for m, _ in ms], dtype=np.int32)
        shift = np.array([s for _, s in ms], dtype=np.int32)

        lut, lut_scale, lut_zp = None, 0.0, 0
        act_min, act_max = Q_MIN, Q_MAX
        if hidden_layer and use_lut:
            lut_scale, lut_zp = _asym_params(post.min(), post.max())
            codes = np.arange(Q_MIN, Q_MAX + 1, dtype=np.float64)
            vals = act((codes - o_zp) * o_scale)
            lut = np.clip(round_half_away(vals / lut_scale) + lut_zp,
                          Q_MIN, Q_MAX).astype(np.int8)
            next_scale, next_zp = lut_scale, lut_zp
        else:
            if hidden_layer:  # relu
                act_min = o_zp
            next_scale, next_zp = o_scale, o_zp

        layers.append(QuantLayer(
            w=wq, bias=bq.astype(np.int32), mult=mult, shift=shift,
            in_zp=cur_zp, out_zp=o_zp, act_min=act_min, act_max=act_max,
            lut=lut, lut_out_scale=lut_scale, lut_out_zp=lut_zp))
        cur_scale, cur_zp = next_scale, next_zp
        out_scale, out_zp = o_scale, o_zp
        h = post

    return QuantNet(hidden=net.hidden, layers=layers, in_scale=in_scale,
                    in_zp=in_zp, out_scale=out_scale, out_zp=out_zp)


def quantize_input(qnet: QuantNet, x) -> np.ndarray:
    prod = np.asarray(x, dtype=np.float32) * np.float32(qnet.in_inv_scale)  # float32 multiply
    q = round_half_away(prod.astype(np.float64)) + qnet.in_zp
    return np.clip(q, Q_MIN, Q_MAX).astype(np.int8)


def dequantize_output(qnet: QuantNet, q) -> np.ndarray:
    d = (np.asarray(q, dtype=np.int32) - qnet.out_zp).astype(np.float32)
    return d * np.float32(qnet.out_scale)


def _layer_i8(layer: QuantLayer, xq: np.ndarray) -> np.ndarray:
    x = xq.astype(np.int64) - layer.in_zp
    acc = x @ layer.w.astype(np.int64).T + layer.bias.astype(np.int64)
    if acc.size and (acc.min() < INT32_MIN or acc.max() > INT32_MAX):
        raise OverflowError("accumulator overflows int32")
    pre = requantize(acc, layer.mult, layer.shift) + layer.out_zp
    pre = np.clip(pre, layer.act_min, layer.act_max)
    if layer.lut is not None:
        return layer.lut[pre + 128]
    return pre.astype(np.int8)


def forward_i8(qnet: QuantNet, x_float) -> tuple[np.ndarray, np.ndarray]:
    """Float in -> (dequantized float32 output, int8 output codes)."""
    h = quantize_input(qnet, x_float)
    for layer in qnet.layers:
        h = _layer_i8(layer, h)
    return dequantize_output(qnet, h), h


def error_stats(y_i8, y_f32) -> dict:
    a = np.asarray(y_i8, dtype=np.float64)
    b = np.asarray(y_f32, dtype=np.float64)
    d = a - b
    ref_rms = math.sqrt(float(np.mean(b * b)))
    return {
        "max_abs": float(np.abs(d).max()),
        "rel_rms": math.sqrt(float(np.mean(d * d))) / ref_rms if ref_rms > 0 else float("inf"),
    }
