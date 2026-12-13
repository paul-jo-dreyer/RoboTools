#pragma once
#include <math.h>
#include <stdint.h>

namespace robotools::nn {

// TFLite MultiplyByQuantizedMultiplier, identical to CMSIS-NN's arm_nn_requantize
// built without CMSIS_NN_USE_SINGLE_ROUNDING:
//   result = RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(acc << left, mult), right)
// with left = max(shift, 0), right = max(-shift, 0). `shift > 0` means a left shift.
//
// Contract (as in the Python reference): mult >= 0 and acc << left fits int32. The left
// shift is done in int64 so it cannot be UB. Because mult >= 0, the SRDHM saturation case
// (both operands INT32_MIN) cannot occur and is not handled.
// Right shifts of negative values assume arithmetic shift (implementation-defined before
// C++20; arithmetic on GCC/Clang and on both firmware targets, as TFLite/CMSIS-NN assume).
inline int32_t requantize(int32_t acc, int32_t mult, int32_t shift) {
  const int32_t left = shift > 0 ? shift : 0;
  const int32_t right = shift > 0 ? 0 : -shift;

  // SaturatingRoundingDoublingHighMul: (x * mult + nudge) / 2^31, truncating toward zero.
  const int64_t x = static_cast<int64_t>(acc) * (int64_t{1} << left);
  const int64_t p = x * static_cast<int64_t>(mult);
  const int64_t nudge = p >= 0 ? (int64_t{1} << 30) : (int64_t{1} - (int64_t{1} << 30));
  const int64_t hi = (p + nudge) / (int64_t{1} << 31);  // C division truncates toward zero

  // RoundingDivideByPOT: round half away from zero. right may be up to 31, so use int64.
  const int64_t mask = (int64_t{1} << right) - 1;
  const int64_t rem = hi & mask;
  const int64_t thr = (mask >> 1) + (hi < 0 ? 1 : 0);
  return static_cast<int32_t>((hi >> right) + (rem > thr ? 1 : 0));
}

// q = clamp(roundf(x * inv_scale) + zp, -128, 127). The multiply is a plain float32
// multiply; build with -ffp-contract=off so it is never fused (ruling R7).
inline int8_t quantize_input(float x, float inv_scale, int32_t zp) {
  float r = roundf(x * inv_scale);
  // Pre-clamp so the float->int conversion is always defined (also maps NaN to 256).
  // Any |r| >= 256 saturates after adding zp in [-128, 127], so results are unchanged.
  r = r < 256.0f ? r : 256.0f;
  r = r > -256.0f ? r : -256.0f;
  int32_t v = static_cast<int32_t>(r) + zp;
  v = v < -128 ? -128 : v;
  v = v > 127 ? 127 : v;
  return static_cast<int8_t>(v);
}

// y = float(q - zp) * scale.
inline float dequantize_output(int8_t q, float scale, int32_t zp) {
  return static_cast<float>(static_cast<int32_t>(q) - zp) * scale;
}

}  // namespace robotools::nn
