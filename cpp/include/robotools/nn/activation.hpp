#pragma once
#include <math.h>

#include <stdint.h>

namespace robotools::nn {

enum class Act : uint8_t { ReLU, GELU, Sigmoid, Tanh };

template <Act A>
inline float activate(float x);

template <>
inline float activate<Act::ReLU>(float x) {
  return x > 0.0f ? x : 0.0f;
}
template <>
inline float activate<Act::GELU>(float x) {
  return 0.5f * x * (1.0f + erff(x * 0.70710678f));
}
template <>
inline float activate<Act::Sigmoid>(float x) {
  return 1.0f / (1.0f + expf(-x));
}
template <>
inline float activate<Act::Tanh>(float x) {
  return tanhf(x);
}

}  // namespace robotools::nn
