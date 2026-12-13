// Table of benchmarkable nets: one entry per (hidden, kernel, activation).
#pragma once
#include <stddef.h>
#include <stdint.h>

// Kernel ids (NetEntry::kernel). Wire names are mapped in protocol.cpp.
enum class KernelId : uint8_t { F32Portable = 0, I8Portable = 1, I8Cmsisnn = 2 };
// Activation ids (NetEntry::act) are robotools::nn::Act values cast to uint8_t.

// Times `n` forward passes over inputs[(start_idx + i) % MLPB_N_INPUTS] (each MLPB_IN
// floats), writing per-pass cycle counts. f32: kern = e2e. int8: e2e = quantize + kernel +
// dequantize, kern = kernel only. `blob` is the net's blob in the chosen placement.
using BatchFn = void (*)(const void* blob, const float* inputs, uint32_t start_idx, uint16_t n,
                         uint32_t* e2e, uint32_t* kern);
// Runs the first MLPB_N_CHECK fixture inputs through the e2e path; out is [16][MLPB_OUT].
using CheckFn = void (*)(const void* blob, float* out);

struct NetEntry {
  uint16_t hidden;
  uint8_t kernel;
  uint8_t act;
  size_t blob_bytes;
  const void* flash_blob;
  BatchFn run_batch;
  CheckFn check;
};

const NetEntry* find_net(uint16_t hidden, uint8_t kernel, uint8_t act);

// Fixture facts, so other translation units need not include the generated headers.
struct FixtureInfo {
  uint16_t in, out, n_inputs, n_check;
  const char* hash;       // MLPB_FIXTURE_HASH
  const float* inputs;    // [n_inputs][in], in flash
  float* inputs_ram;      // [n_inputs][in] RAM buffer; RUN copies `inputs` here
  float* check_out;       // scratch for CheckFn, [n_check][out]
};
const FixtureInfo& fixture();
