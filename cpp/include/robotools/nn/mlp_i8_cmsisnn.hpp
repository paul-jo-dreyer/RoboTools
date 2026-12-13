#pragma once
// int8 MLP whose dense layers run through ARM CMSIS-NN (kernel name `i8-cmsisnn`, Teensy 4.1).
// Bit-identical to forward_i8_kernel (mlp_i8.hpp): same int32 accumulation, same
// MultiplyByQuantizedMultiplier requantization, same clamp, same activation LUT.
//
// Pinned CMSIS-NN: v8.0.0 (https://github.com/ARM-software/CMSIS-NN, tag object
// fec5933914, commit 13c97dbb6f781d4aab38ed34e6e441f42b79aff4, 2026-08-20). The host test
// build downloads this tag's tarball and checks its SHA256 (cpp/tests/CMakeLists.txt).
//
// API findings for v8.0.0 (Include/arm_nnfunctions.h):
//  - Per-channel FC exists: arm_fully_connected_per_channel_s8(ctx, fc_params,
//    cmsis_nn_per_channel_quant_params{multiplier*, shift*}, input/filter/bias/output dims, ...).
//    (arm_fully_connected_wrapper_s8 with cmsis_nn_quant_params dispatches to it; per-tensor
//    arm_fully_connected_s8 also exists.) So `[quant] per_channel = true` stays.
//  - Kernel sums: arm_vector_sum_s8(buf, cols, rows, w, lhs_offset=input_offset, rhs_offset=0,
//    bias) precomputes bias + input_offset * rowsum(W). Only the Helium (ARM_MATH_MVEI) path
//    reads them, from ctx->buf. arm_fully_connected_s8_get_buffer_size() returns
//    C_out * 4 on MVE and 0 otherwise (DSP path: Cortex-M7; generic C path: host x86).
//    The Teensy 4.1's Cortex-M7 has the DSP extension and no MVE, so it needs no ctx buffer
//    and no kernel sums: cmsisnn_ctx_bytes() == 0 there and on the host for every H.
//  - Requantization is arm_nn_requantize; without CMSIS_NN_USE_SINGLE_ROUNDING it is the
//    TFLite double-rounding MultiplyByQuantizedMultiplier, identical to robotools requantize.
//    Never define CMSIS_NN_USE_SINGLE_ROUNDING.
//
// Precomputation (ruling R4): cmsisnn_prepare() computes any kernel sums once at network
// setup, outside the timed region, into caller-owned storage (CmsisnnCtx). On MVE targets that
// is (2*H + Out) * 4 bytes; on Cortex-M7 and the host it is a no-op, 0 bytes are needed
// (CmsisnnCtx still holds one placeholder int32 so it is never a zero-size array). The MVE
// kernel-sum branch is not exercised by any test here (no Helium hardware in this project).
//
// CMSIS-NN parameter mapping per layer (QLayerI8 L, weights W[N][M] row-major):
//   input_offset = -L.in_zp, filter_offset = 0, output_offset = L.out_zp,
//   activation = {L.act_min, L.act_max}, multiplier/shift = L.mult/L.shift (per channel),
//   input_dims = {1,1,1,M}, filter_dims = {n=M, 1, 1, c=N}, bias/output dims c = N.
// CMSIS-NN applies the clamp; the LUT step reuses detail::lut_i8 from the portable kernel.
//
// Host build: the four needed C sources (arm_fully_connected_per_channel_s8.c,
// arm_fully_connected_get_buffer_sizes_s8.c, arm_vector_sum_s8.c,
// arm_nn_vec_mat_mult_t_per_ch_s8.c) compile cleanly with host gcc using CMSIS-NN's generic C
// paths, so the [cmsisnn] test runs on the host. It does not exercise the DSP (SMLAD) path the
// Teensy runs; Task 10's CHECK verifies that on the device.
//
// Weights may live in flash or RAM: QLayerI8 holds non-owning pointers. No heap, no exceptions.
// Compiled only when MLPB_HAVE_CMSISNN is defined (CMSIS-NN headers must be on the include path).
#include <stddef.h>
#include <stdint.h>

#include "robotools/nn/mlp_i8.hpp"

#if defined(MLPB_HAVE_CMSISNN)
#include "arm_nnfunctions.h"

namespace robotools::nn {

namespace detail {
#if defined(ARM_MATH_MVEI)
inline constexpr bool kCmsisnnKernelSums = true;
#else
inline constexpr bool kCmsisnnKernelSums = false;
#endif

// Kernel-sum words for one layer with N outputs (0 when the target does not use them).
constexpr size_t cmsisnn_layer_words(int n) {
  return kCmsisnnKernelSums ? static_cast<size_t>(n) : 0;
}

inline cmsis_nn_dims cmsisnn_dims(int32_t n, int32_t c) {
  cmsis_nn_dims d;
  d.n = n;
  d.h = 1;
  d.w = 1;
  d.c = c;
  return d;
}

// One dense layer N x M through arm_fully_connected_per_channel_s8, then the shared LUT.
// kernel_sum: this layer's precomputed sums (MVE only), else nullptr.
template <int N, int M>
inline void dense_i8_cmsisnn(const QLayerI8& L, const int8_t* x, int8_t* y,
                             int32_t* kernel_sum) {
  cmsis_nn_context ctx;
  ctx.buf = kernel_sum;
  ctx.size = static_cast<int32_t>(cmsisnn_layer_words(N) * sizeof(int32_t));

  cmsis_nn_fc_params fc;
  fc.input_offset = -L.in_zp;
  fc.filter_offset = 0;
  fc.output_offset = L.out_zp;
  fc.activation.min = L.act_min;
  fc.activation.max = L.act_max;

  // CMSIS-NN's struct takes non-const pointers but only reads them.
  cmsis_nn_per_channel_quant_params q;
  q.multiplier = const_cast<int32_t*>(L.mult);
  q.shift = const_cast<int32_t*>(L.shift);

  const cmsis_nn_dims in_d = cmsisnn_dims(1, M);
  const cmsis_nn_dims f_d = cmsisnn_dims(M, N);
  const cmsis_nn_dims b_d = cmsisnn_dims(1, N);
  const cmsis_nn_dims out_d = cmsisnn_dims(1, N);
  // Returns ARM_CMSIS_NN_SUCCESS unless MVE is built without a ctx buffer, which
  // cmsisnn_prepare() rules out at setup.
  (void)arm_fully_connected_per_channel_s8(&ctx, &fc, &q, &in_d, x, &f_d, L.w, &b_d, L.bias,
                                           &out_d, y);
  if (L.lut) {
    for (int o = 0; o < N; ++o) y[o] = lut_i8(L.lut, y[o]);
  }
}

// Precomputes one layer's kernel sums into buf if the target needs them.
template <int N, int M>
inline bool cmsisnn_prepare_layer(const QLayerI8& L, int32_t* buf) {
  const cmsis_nn_dims f_d = cmsisnn_dims(M, N);
  const int32_t need = arm_fully_connected_s8_get_buffer_size(&f_d);
  if (need != static_cast<int32_t>(cmsisnn_layer_words(N) * sizeof(int32_t))) return false;
  if (need == 0) return true;
  if (buf == nullptr) return false;
  return arm_vector_sum_s8(buf, M, N, L.w, -L.in_zp, 0, L.bias) == ARM_CMSIS_NN_SUCCESS;
}
}  // namespace detail

// Bytes of caller-owned context (persistent kernel sums) forward_i8_cmsisnn needs:
// (2*H + Out) * 4 on Helium/MVE targets, 0 on Cortex-M7 (DSP) and the host.
template <int In, int H, int Out>
constexpr size_t cmsisnn_ctx_bytes() {
  return (detail::cmsisnn_layer_words(H) * 2 + detail::cmsisnn_layer_words(Out)) *
         sizeof(int32_t);
}

// Convenience storage for the context; declare it static (or global) so it is not on the stack.
template <int In, int H, int Out>
struct CmsisnnCtx {
  static constexpr size_t kWords = cmsisnn_ctx_bytes<In, H, Out>() / sizeof(int32_t);
  alignas(16) int32_t buf[kWords > 0 ? kWords : 1];
};

// Call once at network setup (outside the timed region). Fills ctx_buf with kernel sums when
// the target needs them (ruling R4). Returns false if CMSIS-NN asks for a buffer size other
// than cmsisnn_ctx_bytes() or the precompute fails. ctx_buf may be nullptr when
// cmsisnn_ctx_bytes() == 0.
template <int In, int H, int Out>
inline bool cmsisnn_prepare(const MlpI8<In, H, Out>& m, int32_t* ctx_buf) {
  int32_t* b0 = ctx_buf;
  int32_t* b1 = ctx_buf ? ctx_buf + detail::cmsisnn_layer_words(H) : nullptr;
  int32_t* b2 = ctx_buf ? ctx_buf + 2 * detail::cmsisnn_layer_words(H) : nullptr;
  return detail::cmsisnn_prepare_layer<H, In>(m.l0, b0) &&
         detail::cmsisnn_prepare_layer<H, H>(m.l1, b1) &&
         detail::cmsisnn_prepare_layer<Out, H>(m.l2, b2);
}

// int8 codes in -> int8 codes out, bit-identical to forward_i8_kernel. ctx_buf must have been
// filled by cmsisnn_prepare() for this network (unused, may be nullptr, when
// cmsisnn_ctx_bytes() == 0).
template <int In, int H, int Out>
inline void forward_i8_cmsisnn(const MlpI8<In, H, Out>& m, const int8_t* xq, int8_t* yq,
                               int32_t* ctx_buf) {
  int32_t* b0 = nullptr;
  int32_t* b1 = nullptr;
  int32_t* b2 = nullptr;
  if (detail::kCmsisnnKernelSums) {
    b0 = ctx_buf;
    b1 = ctx_buf + detail::cmsisnn_layer_words(H);
    b2 = ctx_buf + 2 * detail::cmsisnn_layer_words(H);
  }
  int8_t h0[H];
  int8_t h1[H];
  detail::dense_i8_cmsisnn<H, In>(m.l0, xq, h0, b0);
  detail::dense_i8_cmsisnn<H, H>(m.l1, h0, h1, b1);
  detail::dense_i8_cmsisnn<Out, H>(m.l2, h1, yq, b2);
}

}  // namespace robotools::nn

#endif  // MLPB_HAVE_CMSISNN
