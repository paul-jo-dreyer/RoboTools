// The only translation unit that includes the generated headers (port.hpp first, so the
// board's MLPB_FLASH is in effect).
#include "registry.hpp"

#include "port.hpp"
// clang-format off
#include "mlpb_fixtures.hpp"
#include "mlpb_net_64.hpp"
#include "mlpb_net_128.hpp"
#include "mlpb_net_256.hpp"
// clang-format on
#include "robotools/nn/mlp_f32.hpp"
#include "robotools/nn/mlp_i8.hpp"
#ifdef MLPB_HAVE_CMSISNN
#include "robotools/nn/mlp_i8_cmsisnn.hpp"
#endif

namespace {

using robotools::nn::Act;
namespace nn = robotools::nn;

constexpr int IN = MLPB_IN;
constexpr int OUT = MLPB_OUT;

// Forces `p`'s pointee to be considered written/read here, so the timed forward pass cannot
// be dropped as dead code or sunk past the closing cycles() read.
inline void sink(const void* p) { __asm__ __volatile__("" : : "r"(p) : "memory"); }

template <int H, const mlpb::F32Layout& L>
inline nn::MlpF32<IN, H, OUT> make_f32(const void* blob) {
  return nn::mlp_f32_from_blob<IN, H, OUT>(static_cast<const float*>(blob), L.w[0], L.b[0],
                                           L.w[1], L.b[1], L.w[2], L.b[2]);
}

template <int H, const mlpb::I8Layout& L>
inline nn::MlpI8<IN, H, OUT> make_i8(const void* blob) {
  return nn::mlp_i8_from_blob<IN, H, OUT>(
      static_cast<const uint8_t*>(blob), L.w, L.bias, L.mult, L.shift, L.lut, L.has_lut,
      L.in_zp, L.out_zp, L.act_min, L.act_max, L.input_inv_scale, L.input_zp, L.output_scale,
      L.output_zp);
}

// BatchFns are MLPB_FAST_CODE (IRAM on the ESP32, ruling R12) and `flatten`, so the whole
// kernel is inlined into them and the timed loop runs no flash-resident code of ours; only
// libm/libgcc calls (expf, erff, tanhf, roundf, __divsf3) leave the function.
#define MLPB_BATCH_FN MLPB_FAST_CODE __attribute__((flatten, noinline))

template <int H, const mlpb::F32Layout& L, Act A>
MLPB_BATCH_FN void batch_f32(const void* blob, const float* inputs, uint32_t start_idx, uint16_t n,
               uint32_t* e2e, uint32_t* kern) {
  const auto m = make_f32<H, L>(blob);
  float y[OUT];
  for (uint16_t i = 0; i < n; ++i) {
    const float* x = inputs + static_cast<size_t>((start_idx + i) % MLPB_N_INPUTS) * IN;
    sink(x);
    const uint32_t t0 = port::cycles();
    nn::forward_f32<IN, H, OUT, A>(m, x, y);
    sink(y);
    const uint32_t t1 = port::cycles();
    e2e[i] = t1 - t0;
    kern[i] = t1 - t0;
  }
}

template <int H, const mlpb::I8Layout& L>
MLPB_BATCH_FN void batch_i8(const void* blob, const float* inputs, uint32_t start_idx, uint16_t n,
              uint32_t* e2e, uint32_t* kern) {
  const auto m = make_i8<H, L>(blob);
  int8_t xq[IN];
  int8_t yq[OUT];
  float y[OUT];
  for (uint16_t i = 0; i < n; ++i) {
    const float* x = inputs + static_cast<size_t>((start_idx + i) % MLPB_N_INPUTS) * IN;
    sink(x);
    const uint32_t t0 = port::cycles();
    nn::quantize_vec(m, x, xq);
    sink(xq);
    const uint32_t t1 = port::cycles();
    nn::forward_i8_kernel(m, xq, yq);
    sink(yq);
    const uint32_t t2 = port::cycles();
    nn::dequantize_vec(m, yq, y);
    sink(y);
    const uint32_t t3 = port::cycles();
    e2e[i] = t3 - t0;
    kern[i] = t2 - t1;
  }
}

#ifdef MLPB_HAVE_CMSISNN
// Same timing split as batch_i8; kern covers the CMSIS-NN forward pass only. Kernel-sum
// precompute (a no-op on Cortex-M7) happens once per call, before the timed loop (R4).
template <int H, const mlpb::I8Layout& L>
MLPB_BATCH_FN void batch_i8_cmsisnn(const void* blob, const float* inputs, uint32_t start_idx,
                                    uint16_t n, uint32_t* e2e, uint32_t* kern) {
  static nn::CmsisnnCtx<IN, H, OUT> ctx;
  const auto m = make_i8<H, L>(blob);
  nn::cmsisnn_prepare(m, ctx.buf);
  int8_t xq[IN];
  int8_t yq[OUT];
  float y[OUT];
  for (uint16_t i = 0; i < n; ++i) {
    const float* x = inputs + static_cast<size_t>((start_idx + i) % MLPB_N_INPUTS) * IN;
    sink(x);
    const uint32_t t0 = port::cycles();
    nn::quantize_vec(m, x, xq);
    sink(xq);
    const uint32_t t1 = port::cycles();
    nn::forward_i8_cmsisnn(m, xq, yq, ctx.buf);
    sink(yq);
    const uint32_t t2 = port::cycles();
    nn::dequantize_vec(m, yq, y);
    sink(y);
    const uint32_t t3 = port::cycles();
    e2e[i] = t3 - t0;
    kern[i] = t2 - t1;
  }
}

template <int H, const mlpb::I8Layout& L>
void check_i8_cmsisnn(const void* blob, float* out) {
  static nn::CmsisnnCtx<IN, H, OUT> ctx;
  const auto m = make_i8<H, L>(blob);
  nn::cmsisnn_prepare(m, ctx.buf);
  for (int i = 0; i < MLPB_N_CHECK; ++i) {
    int8_t xq[IN];
    int8_t yq[OUT];
    nn::quantize_vec(m, mlpb::mlpb_inputs[i], xq);
    nn::forward_i8_cmsisnn(m, xq, yq, ctx.buf);
    nn::dequantize_vec(m, yq, out + i * OUT);
  }
}
#endif  // MLPB_HAVE_CMSISNN

template <int H, const mlpb::F32Layout& L, Act A>
void check_f32(const void* blob, float* out) {
  const auto m = make_f32<H, L>(blob);
  for (int i = 0; i < MLPB_N_CHECK; ++i) {
    nn::forward_f32<IN, H, OUT, A>(m, mlpb::mlpb_inputs[i], out + i * OUT);
  }
}

template <int H, const mlpb::I8Layout& L>
void check_i8(const void* blob, float* out) {
  const auto m = make_i8<H, L>(blob);
  for (int i = 0; i < MLPB_N_CHECK; ++i) {
    int8_t xq[IN];
    int8_t yq[OUT];
    nn::quantize_vec(m, mlpb::mlpb_inputs[i], xq);
    nn::forward_i8_kernel(m, xq, yq);
    nn::dequantize_vec(m, yq, out + i * OUT);
  }
}

constexpr uint8_t kF32 = static_cast<uint8_t>(KernelId::F32Portable);
constexpr uint8_t kI8 = static_cast<uint8_t>(KernelId::I8Portable);

#define MLPB_F32_ENTRY(NS, ACT, ACT_NAME)                                               \
  NetEntry {                                                                             \
    mlpb::NS::H, kF32, static_cast<uint8_t>(ACT), sizeof(mlpb::NS::f32_blob),            \
        mlpb::NS::f32_blob, &batch_f32<mlpb::NS::H, mlpb::NS::f32_layout, ACT>,          \
        &check_f32<mlpb::NS::H, mlpb::NS::f32_layout, ACT>                               \
  }
#define MLPB_I8_ENTRY(NS, ACT, ACT_NAME)                                                 \
  NetEntry {                                                                             \
    mlpb::NS::H, kI8, static_cast<uint8_t>(ACT), sizeof(mlpb::NS::i8_blob_##ACT_NAME),   \
        mlpb::NS::i8_blob_##ACT_NAME,                                                     \
        &batch_i8<mlpb::NS::H, mlpb::NS::i8_layout_##ACT_NAME>,                          \
        &check_i8<mlpb::NS::H, mlpb::NS::i8_layout_##ACT_NAME>                           \
  }
#ifdef MLPB_HAVE_CMSISNN
constexpr uint8_t kCmsis = static_cast<uint8_t>(KernelId::I8Cmsisnn);
#define MLPB_CMSIS_ENTRY(NS, ACT, ACT_NAME)                                              \
  NetEntry {                                                                             \
    mlpb::NS::H, kCmsis, static_cast<uint8_t>(ACT), sizeof(mlpb::NS::i8_blob_##ACT_NAME), \
        mlpb::NS::i8_blob_##ACT_NAME,                                                     \
        &batch_i8_cmsisnn<mlpb::NS::H, mlpb::NS::i8_layout_##ACT_NAME>,                  \
        &check_i8_cmsisnn<mlpb::NS::H, mlpb::NS::i8_layout_##ACT_NAME>                   \
  }
#define MLPB_CMSIS_ENTRIES(NS)                                                        \
  MLPB_CMSIS_ENTRY(NS, Act::ReLU, relu), MLPB_CMSIS_ENTRY(NS, Act::GELU, gelu),      \
      MLPB_CMSIS_ENTRY(NS, Act::Sigmoid, sigmoid), MLPB_CMSIS_ENTRY(NS, Act::Tanh, tanh)
#define MLPB_NET_CMSIS(NS) , MLPB_CMSIS_ENTRIES(NS)
#else
#define MLPB_NET_CMSIS(NS)
#endif
#define MLPB_NET_ENTRIES(NS)                                                         \
  MLPB_F32_ENTRY(NS, Act::ReLU, relu), MLPB_F32_ENTRY(NS, Act::GELU, gelu),          \
      MLPB_F32_ENTRY(NS, Act::Sigmoid, sigmoid), MLPB_F32_ENTRY(NS, Act::Tanh, tanh), \
      MLPB_I8_ENTRY(NS, Act::ReLU, relu), MLPB_I8_ENTRY(NS, Act::GELU, gelu),         \
      MLPB_I8_ENTRY(NS, Act::Sigmoid, sigmoid), MLPB_I8_ENTRY(NS, Act::Tanh, tanh)

// i8-cmsisnn entries exist only where MLPB_HAVE_CMSISNN is defined (Teensy 4.1).
const NetEntry kNets[] = {
    MLPB_NET_ENTRIES(h64) MLPB_NET_CMSIS(h64),
    MLPB_NET_ENTRIES(h128) MLPB_NET_CMSIS(h128),
    MLPB_NET_ENTRIES(h256) MLPB_NET_CMSIS(h256),
};

}  // namespace

const NetEntry* find_net(uint16_t hidden, uint8_t kernel, uint8_t act) {
  for (const NetEntry& e : kNets) {
    if (e.hidden == hidden && e.kernel == kernel && e.act == act) return &e;
  }
  return nullptr;
}

const FixtureInfo& fixture() {
  static float check_out[MLPB_N_CHECK][MLPB_OUT];
  alignas(16) static float inputs_ram[MLPB_N_INPUTS][MLPB_IN];
  static const FixtureInfo info{MLPB_IN,          MLPB_OUT,         MLPB_N_INPUTS,
                                MLPB_N_CHECK,     MLPB_FIXTURE_HASH, &mlpb::mlpb_inputs[0][0],
                                &inputs_ram[0][0], &check_out[0][0]};
  return info;
}
