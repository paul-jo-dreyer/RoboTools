#pragma once
#include <stddef.h>

#include "robotools/nn/activation.hpp"

namespace robotools::nn {

// Weights are row-major W[out][in]. Pointers are non-owning.
template <int In, int H, int Out>
struct MlpF32 {
  const float *w0, *b0, *w1, *b1, *w2, *b2;
};

template <int In, int H, int Out>
inline MlpF32<In, H, Out> mlp_f32_from_blob(const float* blob, size_t off_w0, size_t off_b0,
                                            size_t off_w1, size_t off_b1, size_t off_w2,
                                            size_t off_b2) {
  return {blob + off_w0, blob + off_b0, blob + off_w1, blob + off_b1, blob + off_w2, blob + off_b2};
}

namespace detail {
template <Act A, int N, int M>
inline void dense_f32(const float* w, const float* b, const float* x, float* y) {
  for (int o = 0; o < N; ++o) {
    const float* row = w + static_cast<size_t>(o) * M;
    float acc = b[o];
    for (int i = 0; i < M; ++i) acc += row[i] * x[i];
    y[o] = activate<A>(acc);
  }
}
}  // namespace detail

// Hidden layers use activation A; the output layer is linear.
template <int In, int H, int Out, Act A>
inline void forward_f32(const MlpF32<In, H, Out>& m, const float* x, float* y) {
  float h0[H];
  float h1[H];
  detail::dense_f32<A, H, In>(m.w0, m.b0, x, h0);
  detail::dense_f32<A, H, H>(m.w1, m.b1, h0, h1);
  // Output layer (linear, no activation).
  for (int o = 0; o < Out; ++o) {
    const float* row = m.w2 + static_cast<size_t>(o) * H;
    float acc = m.b2[o];
    for (int i = 0; i < H; ++i) acc += row[i] * h1[i];
    y[o] = acc;
  }
}

}  // namespace robotools::nn
