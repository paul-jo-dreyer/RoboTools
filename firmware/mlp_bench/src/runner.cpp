#include "runner.hpp"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "registry.hpp"

namespace runner {

namespace {

// Per-pass results of one batch. Static: no heap use during a RUN.
uint32_t g_e2e[kMaxBatch];
uint32_t g_kern[kMaxBatch];

// Small line buffer so S lines go out in a few large writes instead of many tiny ones.
class LineOut {
 public:
  explicit LineOut(Print& out) : out_(out) {}
  ~LineOut() { flush(); }
  void line(const char* fmt, ...) __attribute__((format(printf, 2, 3))) {
    if (len_ + kLineMax > sizeof(buf_)) flush();
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(buf_ + len_, kLineMax, fmt, ap);
    va_end(ap);
    if (n > 0) len_ += static_cast<size_t>(n) < kLineMax ? static_cast<size_t>(n) : kLineMax - 1;
  }
  void flush() {
    if (len_) out_.write(reinterpret_cast<const uint8_t*>(buf_), len_);
    len_ = 0;
  }

 private:
  static constexpr size_t kLineMax = 64;
  Print& out_;
  char buf_[512];
  size_t len_ = 0;
};

// Runs n passes from start_idx in chunks of kChunk, accumulating the timed span and the
// disturbance fires over the chunks (see runner.hpp).
void timed_passes(const NetEntry& e, const void* blob, const float* inputs, uint32_t start_idx,
                  uint32_t n, uint64_t* duration, uint32_t* fires) {
  for (uint32_t i = 0; i < n; i += kChunk) {
    const uint16_t m = static_cast<uint16_t>(n - i < kChunk ? n - i : kChunk);
    const uint32_t f0 = port::disturbance_fires();
    const uint32_t c0 = port::cycles();
    e.run_batch(blob, inputs, start_idx + i, m, g_e2e + i, g_kern + i);
    const uint32_t c1 = port::cycles();
    const uint32_t f1 = port::disturbance_fires();
    *duration += c1 - c0;
    *fires += f1 - f0;
  }
}

}  // namespace

RunStatus run(const RunRequest& rq, Print& out) {
  LineOut lo(out);

  // 1. Net.
  const NetEntry* e = find_net(rq.hidden, rq.kernel, rq.act);
  if (!e) {
    lo.line("UNSUPPORTED no such net on this board\n");
    return RunStatus::Unsupported;
  }

  // 2. Placement. Flash runs the blob in place; RAM regions run a copy.
  if (!port::region_supported(rq.placement)) {
    lo.line("UNSUPPORTED placement not on this board\n");
    return RunStatus::Unsupported;
  }
  const void* blob = e->flash_blob;
  if (rq.placement != port::Region::Flash) {
    size_t cap = 0;
    uint8_t* buf = port::region_buffer(rq.placement, &cap);
    if (!buf || e->blob_bytes > cap) {
      lo.line("NOFIT %lu %lu\n", static_cast<unsigned long>(e->blob_bytes),
              static_cast<unsigned long>(cap));
      return RunStatus::NoFit;
    }
    memcpy(buf, e->flash_blob, e->blob_bytes);
    blob = buf;
  }

  // 3. Inputs in RAM.
  const FixtureInfo& fx = fixture();
  memcpy(fx.inputs_ram, fx.inputs, sizeof(float) * fx.n_inputs * fx.in);
  const float* inputs = fx.inputs_ram;

  // Drain the UART before anything is timed: a pending TX-empty interrupt would otherwise
  // land on the bench core during the first passes.
  out.flush();

  // 4. Disturbance.
  const uint32_t body_cycles =
      static_cast<uint32_t>(static_cast<uint64_t>(rq.body_us) * port::cpu_hz() / 1000000u);
  if (!port::disturbance_start(rq.rate_hz, body_cycles, rq.core)) {
    port::disturbance_stop();
    lo.line("UNSUPPORTED disturbance (core or rate) not available\n");
    return RunStatus::Unsupported;
  }

  // 5. Warmup, discarded.
  uint64_t duration = 0;
  uint32_t fires = 0;
  for (uint32_t w = 0; w < rq.warmup;) {
    const uint32_t n = rq.warmup - w < kMaxBatch ? rq.warmup - w : kMaxBatch;
    uint64_t d = 0;
    uint32_t f = 0;
    timed_passes(*e, blob, inputs, w, n, &d, &f);
    w += n;
  }

  // 6. Timed batches. Buffers are cleared first so an unwritten slot would show up as 0.
  uint32_t batch_idx = 0;
  for (uint32_t done = 0; done < rq.samples; ++batch_idx) {
    const uint32_t n = rq.samples - done < rq.batch ? rq.samples - done : rq.batch;
    memset(g_e2e, 0, sizeof(uint32_t) * n);
    memset(g_kern, 0, sizeof(uint32_t) * n);
    out.flush();  // previous batch's S lines fully sent
    timed_passes(*e, blob, inputs, done, n, &duration, &fires);
    lo.line("B %lu\n", static_cast<unsigned long>(batch_idx));
    for (uint32_t i = 0; i < n; ++i) {
      lo.line("S %lu %lu\n", static_cast<unsigned long>(g_e2e[i]),
              static_cast<unsigned long>(g_kern[i]));
    }
    lo.flush();
    done += n;
  }

  // 7. Done.
  port::disturbance_stop();
  lo.line("DONE fires=%lu duration_cycles=%llu\n", static_cast<unsigned long>(fires),
          static_cast<unsigned long long>(duration));
  return RunStatus::Ok;
}

}  // namespace runner
