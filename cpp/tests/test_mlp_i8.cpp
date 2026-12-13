#include <catch2/catch_test_macros.hpp>
#include <stdint.h>

#include "mlpb_fixtures.hpp"
#include "mlpb_net_128.hpp"
#include "mlpb_net_256.hpp"
#include "mlpb_net_64.hpp"
#include "robotools/nn/mlp_i8.hpp"
#include "robotools/nn/quant.hpp"

using robotools::nn::requantize;

TEST_CASE("requantize known vectors", "[i8]") {
  // quantize_multiplier(0.25) == (2**30, -1); quantize_multiplier(0.5) == (2**30, 0).
  constexpr int32_t kQ = 1 << 30;
  REQUIRE(requantize(1000, kQ, -1) == 250);
  REQUIRE(requantize(6, kQ, -1) == 2);    // 1.5 -> 2 (round half away from zero)
  REQUIRE(requantize(-6, kQ, -1) == -2);  // -1.5 -> -2
  REQUIRE(requantize(1 << 30, kQ, 0) == (1 << 29));  // large magnitude, no overflow
}

TEST_CASE("cycle delta survives wrap", "[i8]") {
  uint32_t a = 0xFFFFFF00u, b = 0x00000100u;
  REQUIRE(b - a == 0x200u);
}

namespace {

template <int H>
void check_act(const mlpb::I8Layout& L, const uint8_t* blob,
               const int8_t (&expected)[16][MLPB_OUT], const char* name) {
  auto m = robotools::nn::mlp_i8_from_blob<MLPB_IN, H, MLPB_OUT>(
      blob, L.w, L.bias, L.mult, L.shift, L.lut, L.has_lut, L.in_zp, L.out_zp, L.act_min,
      L.act_max, L.input_inv_scale, L.input_zp, L.output_scale, L.output_zp);
  for (int i = 0; i < MLPB_N_CHECK; ++i) {
    int8_t xq[MLPB_IN];
    int8_t yq[MLPB_OUT];
    robotools::nn::quantize_vec(m, mlpb::mlpb_inputs[i], xq);
    robotools::nn::forward_i8_kernel(m, xq, yq);
    for (int j = 0; j < MLPB_OUT; ++j) {
      INFO("H=" << H << " act=" << name << " i=" << i << " j=" << j << " y=" << int(yq[j])
                << " e=" << int(expected[i][j]));
      REQUIRE(yq[j] == expected[i][j]);
    }
  }
}

}  // namespace

#define CHECK_NET_I8(NS)                                                                    \
  do {                                                                                      \
    constexpr int H = mlpb::NS::H;                                                          \
    check_act<H>(mlpb::NS::i8_layout_relu, mlpb::NS::i8_blob_relu,                          \
                 mlpb::NS::expected_i8_relu, "relu");                                       \
    check_act<H>(mlpb::NS::i8_layout_gelu, mlpb::NS::i8_blob_gelu,                          \
                 mlpb::NS::expected_i8_gelu, "gelu");                                       \
    check_act<H>(mlpb::NS::i8_layout_sigmoid, mlpb::NS::i8_blob_sigmoid,                    \
                 mlpb::NS::expected_i8_sigmoid, "sigmoid");                                 \
    check_act<H>(mlpb::NS::i8_layout_tanh, mlpb::NS::i8_blob_tanh,                          \
                 mlpb::NS::expected_i8_tanh, "tanh");                                       \
  } while (0)

TEST_CASE("forward_i8 bit-exact", "[i8]") {
  CHECK_NET_I8(h64);
  CHECK_NET_I8(h128);
  CHECK_NET_I8(h256);
}
