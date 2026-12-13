#pragma once
#include <stddef.h>
#include <stdint.h>

#include "robotools/nn/quant.hpp"

namespace robotools::nn {

// One int8 dense layer. Pointers are non-owning. Weights are row-major int8 W[out][in]
// (symmetric, zp 0); bias/mult/shift are per output channel.
//   acc[o] = bias[o] + sum_i w[o,i] * (x[i] - in_zp)          (int32)
//   pre[o] = clamp(requantize(acc[o], mult[o], shift[o]) + out_zp, act_min, act_max)
//   y[o]   = lut ? lut[pre[o] + 128] : pre[o]
struct QLayerI8 {
  const int8_t* w;
  const int32_t* bias;
  const int32_t* mult;
  const int32_t* shift;
  int32_t in_zp, out_zp, act_min, act_max;
  const int8_t* lut;  // nullptr: no LUT (relu hidden layers, output layer)
};

// Hidden layers l0, l1 apply the activation (via LUT, or relu fused into the clamp);
// l2 is linear.
template <int In, int H, int Out>
struct MlpI8 {
  QLayerI8 l0, l1, l2;
  float in_inv_scale;
  int32_t in_zp;
  float out_scale;
  int32_t out_zp;
};

// Builds an MlpI8 from an int8 blob and its layout values. All offsets are byte offsets.
// Array arguments are 3 entries (one per layer) except lut_off (2: hidden layers only,
// ignored when !has_lut). Firmware/test glue passes generated layout fields directly, e.g.
//   mlp_i8_from_blob<IN, H, OUT>(blob, L.w, L.bias, L.mult, L.shift, L.lut, L.has_lut,
//       L.in_zp, L.out_zp, L.act_min, L.act_max, L.input_inv_scale, L.input_zp,
//       L.output_scale, L.output_zp);
// The blob holds little-endian int32 data at 4-byte-aligned offsets inside a 16-byte-aligned
// array; reading it via reinterpret_cast<const int32_t*> is fine here because the data are
// aligned and both firmware targets (and the host) are little-endian.
template <int In, int H, int Out>
inline MlpI8<In, H, Out> mlp_i8_from_blob(const uint8_t* blob, const size_t* w_off,
                                          const size_t* bias_off, const size_t* mult_off,
                                          const size_t* shift_off, const size_t* lut_off,
                                          bool has_lut, const int32_t* in_zp,
                                          const int32_t* out_zp, const int32_t* act_min,
                                          const int32_t* act_max, float input_inv_scale,
                                          int32_t input_zp, float output_scale,
                                          int32_t output_zp) {
  auto layer = [&](int k, const int8_t* lut) -> QLayerI8 {
    return {reinterpret_cast<const int8_t*>(blob + w_off[k]),
            reinterpret_cast<const int32_t*>(blob + bias_off[k]),
            reinterpret_cast<const int32_t*>(blob + mult_off[k]),
            reinterpret_cast<const int32_t*>(blob + shift_off[k]),
            in_zp[k],
            out_zp[k],
            act_min[k],
            act_max[k],
            lut};
  };
  const int8_t* lut0 = has_lut ? reinterpret_cast<const int8_t*>(blob + lut_off[0]) : nullptr;
  const int8_t* lut1 = has_lut ? reinterpret_cast<const int8_t*>(blob + lut_off[1]) : nullptr;
  return {layer(0, lut0), layer(1, lut1), layer(2, nullptr),
          input_inv_scale, input_zp,  output_scale,     output_zp};
}

namespace detail {
// Activation LUT lookup for a clamped pre-activation code in [-128, 127] (entry c + 128).
// Shared by the portable and CMSIS-NN kernels so both apply the LUT identically.
inline int8_t lut_i8(const int8_t* lut, int32_t pre) { return lut[pre + 128]; }

// Accumulates in int32 like CMSIS-NN; the generator guarantees no overflow
// (the Python reference checks the int64 accumulator fits int32).
template <int N, int M>
inline void dense_i8(const QLayerI8& L, const int8_t* x, int8_t* y) {
  for (int o = 0; o < N; ++o) {
    const int8_t* row = L.w + static_cast<size_t>(o) * M;
    int32_t acc = L.bias[o];
    for (int i = 0; i < M; ++i) {
      acc += static_cast<int32_t>(row[i]) * (static_cast<int32_t>(x[i]) - L.in_zp);
    }
    int32_t pre = requantize(acc, L.mult[o], L.shift[o]) + L.out_zp;
    pre = pre < L.act_min ? L.act_min : pre;
    pre = pre > L.act_max ? L.act_max : pre;
    y[o] = L.lut ? lut_i8(L.lut, pre) : static_cast<int8_t>(pre);
  }
}
}  // namespace detail

// int8 codes in -> int8 codes out. Each layer's input zp comes from its own in_zp (R8).
template <int In, int H, int Out>
inline void forward_i8_kernel(const MlpI8<In, H, Out>& m, const int8_t* xq, int8_t* yq) {
  int8_t h0[H];
  int8_t h1[H];
  detail::dense_i8<H, In>(m.l0, xq, h0);
  detail::dense_i8<H, H>(m.l1, h0, h1);
  detail::dense_i8<Out, H>(m.l2, h1, yq);
}

template <int In, int H, int Out>
inline void quantize_vec(const MlpI8<In, H, Out>& m, const float* x, int8_t* xq) {
  for (int i = 0; i < In; ++i) xq[i] = quantize_input(x[i], m.in_inv_scale, m.in_zp);
}

template <int In, int H, int Out>
inline void dequantize_vec(const MlpI8<In, H, Out>& m, const int8_t* yq, float* y) {
  for (int i = 0; i < Out; ++i) y[i] = dequantize_output(yq[i], m.out_scale, m.out_zp);
}

}  // namespace robotools::nn
