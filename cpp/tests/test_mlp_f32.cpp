#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdio>

#include "mlpb_fixtures.hpp"
#include "mlpb_net_128.hpp"
#include "mlpb_net_256.hpp"
#include "mlpb_net_64.hpp"
#include "robotools/nn/mlp_f32.hpp"

using robotools::nn::Act;

namespace {

template <int H, Act A>
double check_act(const mlpb::F32Layout& L, const float* blob, const float (&expected)[16][MLPB_OUT]) {
  auto m = robotools::nn::mlp_f32_from_blob<MLPB_IN, H, MLPB_OUT>(blob, L.w[0], L.b[0], L.w[1],
                                                                  L.b[1], L.w[2], L.b[2]);
  double max_rel = 0.0;
  for (int i = 0; i < MLPB_N_CHECK; ++i) {
    float y[MLPB_OUT];
    robotools::nn::forward_f32<MLPB_IN, H, MLPB_OUT, A>(m, mlpb::mlpb_inputs[i], y);
    for (int j = 0; j < MLPB_OUT; ++j) {
      double e = expected[i][j];
      double scale = std::fmax(1.0, std::fabs(e));
      double rel = std::fabs(y[j] - e) / scale;
      if (rel > max_rel) max_rel = rel;
      INFO("H=" << H << " i=" << i << " j=" << j << " y=" << y[j] << " e=" << e);
      REQUIRE(rel <= 1e-5);
    }
  }
  return max_rel;
}

}  // namespace

#define CHECK_NET(NS)                                                                          \
  do {                                                                                         \
    constexpr int H = mlpb::NS::H;                                                             \
    const auto& L = mlpb::NS::f32_layout;                                                      \
    const float* B = mlpb::NS::f32_blob;                                                       \
    double r0 = check_act<H, Act::ReLU>(L, B, mlpb::NS::expected_f32_relu);                    \
    double r1 = check_act<H, Act::GELU>(L, B, mlpb::NS::expected_f32_gelu);                    \
    double r2 = check_act<H, Act::Sigmoid>(L, B, mlpb::NS::expected_f32_sigmoid);              \
    double r3 = check_act<H, Act::Tanh>(L, B, mlpb::NS::expected_f32_tanh);                    \
    std::printf("max rel err H%d: relu=%.3g gelu=%.3g sigmoid=%.3g tanh=%.3g\n", H, r0, r1, r2, \
                r3);                                                                           \
  } while (0)

TEST_CASE("forward_f32 matches host reference", "[f32]") {
  CHECK_NET(h64);
  CHECK_NET(h128);
  CHECK_NET(h256);
}
