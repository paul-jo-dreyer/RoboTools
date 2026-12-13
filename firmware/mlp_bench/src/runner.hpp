// RUN: times one net in one placement under one disturbance, streaming B/S/DONE lines.
#pragma once
#include <Print.h>
#include <stdint.h>

#include "port.hpp"

namespace runner {

// Largest `batch` a RUN accepts: the per-pass sample buffers are this size, allocated
// statically (never on the heap during a RUN).
constexpr uint32_t kMaxBatch = 1000;
// Passes per timed chunk (see run()).
constexpr uint32_t kChunk = 50;

// Mirrors the RUN fields. kernel/act are registry ids (protocol.cpp maps the wire names).
struct RunRequest {
  uint16_t hidden;
  uint8_t kernel;
  uint8_t act;
  port::Region placement;
  uint32_t rate_hz;  // 0 = no disturbance
  uint32_t body_us;
  port::Core core;
  uint32_t samples;  // >= 1
  uint32_t batch;    // 1..kMaxBatch
  uint32_t warmup;
};

enum class RunStatus : uint8_t { Ok, NoFit, Unsupported };

// Prints the whole reply except the final OK: `NOFIT ...`, `UNSUPPORTED ...`, or the B/S
// blocks followed by `DONE fires=... duration_cycles=...`. Arguments must already be
// validated (see RunRequest comments).
//
// Timed sample k (0-based) runs input k mod n_inputs; warmup passes use the same order
// from input 0. fires and duration_cycles cover only the timed passes: each batch runs as
// chunks of at most kChunk passes, each chunk's span is cycles() read around run_batch (a
// 32-bit delta, so a chunk must stay under 2^32 cycles: ~17.9 s at 240 MHz, i.e. passes up
// to ~350 ms), and duration_cycles is the 64-bit sum of those spans. fires is the sum of
// the disturbance counter's increase over the same spans. The disturbance keeps running
// during warmup and while S lines are printed, but those fires are not counted.
RunStatus run(const RunRequest& rq, Print& out);

}  // namespace runner
