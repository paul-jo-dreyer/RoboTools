// Built only when the CMSIS-NN host build succeeded (MLPB_HAVE_CMSISNN, see CMakeLists.txt).
#include <catch2/catch_test_macros.hpp>
#include <stdint.h>

#include "mlpb_fixtures.hpp"
#include "mlpb_net_128.hpp"
#include "mlpb_net_256.hpp"
#include "mlpb_net_64.hpp"
#include "robotools/nn/mlp_i8.hpp"
#include "robotools/nn/mlp_i8_cmsisnn.hpp"

namespace {

template <int H>
void check_act_cmsisnn(const mlpb::I8Layout& L, const uint8_t* blob,
                       const int8_t (&expected)[16][MLPB_OUT], const char* name) {
  auto m = robotools::nn::mlp_i8_from_blob<MLPB_IN, H, MLPB_OUT>(
      blob, L.w, L.bias, L.mult, L.shift, L.lut, L.has_lut, L.in_zp, L.out_zp, L.act_min,
      L.act_max, L.input_inv_scale, L.input_zp, L.output_scale, L.output_zp);

  // Caller-owned scratch / precomputed kernel sums, filled once at setup (ruling R4).
  static robotools::nn::CmsisnnCtx<MLPB_IN, H, MLPB_OUT> ctx;
  REQUIRE(robotools::nn::cmsisnn_prepare(m, ctx.buf));

  for (int i = 0; i < MLPB_N_CHECK; ++i) {
    int8_t xq[MLPB_IN];
    int8_t yq[MLPB_OUT];
    int8_t yp[MLPB_OUT];
    robotools::nn::quantize_vec(m, mlpb::mlpb_inputs[i], xq);
    robotools::nn::forward_i8_cmsisnn(m, xq, yq, ctx.buf);
    robotools::nn::forward_i8_kernel(m, xq, yp);
    for (int j = 0; j < MLPB_OUT; ++j) {
      INFO("H=" << H << " act=" << name << " i=" << i << " j=" << j << " cmsis=" << int(yq[j])
                << " portable=" << int(yp[j]) << " e=" << int(expected[i][j]));
      REQUIRE(yq[j] == expected[i][j]);
      REQUIRE(yq[j] == yp[j]);
    }
  }
}

}  // namespace

#define CHECK_NET_CMSISNN(NS)                                                               \
  do {                                                                                      \
    constexpr int H = mlpb::NS::H;                                                          \
    check_act_cmsisnn<H>(mlpb::NS::i8_layout_relu, mlpb::NS::i8_blob_relu,                  \
                         mlpb::NS::expected_i8_relu, "relu");                               \
    check_act_cmsisnn<H>(mlpb::NS::i8_layout_gelu, mlpb::NS::i8_blob_gelu,                  \
                         mlpb::NS::expected_i8_gelu, "gelu");                               \
    check_act_cmsisnn<H>(mlpb::NS::i8_layout_sigmoid, mlpb::NS::i8_blob_sigmoid,            \
                         mlpb::NS::expected_i8_sigmoid, "sigmoid");                         \
    check_act_cmsisnn<H>(mlpb::NS::i8_layout_tanh, mlpb::NS::i8_blob_tanh,                  \
                         mlpb::NS::expected_i8_tanh, "tanh");                               \
  } while (0)

TEST_CASE("cmsisnn bit-exact with portable", "[cmsisnn]") {
  CHECK_NET_CMSISNN(h64);
  CHECK_NET_CMSISNN(h128);
  CHECK_NET_CMSISNN(h256);
}
