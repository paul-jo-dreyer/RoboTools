#if defined(ARDUINO_TEENSY41)
#include <Arduino.h>
#include <IntervalTimer.h>

#include "port.hpp"

namespace port {

namespace {
// Placement buffers. .bss lands in DTCM (tightly coupled, 512 KB shared with stack and
// heap); DMAMEM puts the second buffer in OCRAM (RAM2, 512 KB, cached). Both are static, so
// the linker fails (rather than the run) if they do not fit. Sizes are the brief's.
constexpr size_t kDtcmBytes = 256 * 1024;
constexpr size_t kOcramBytes = 400 * 1024;
alignas(32) uint8_t g_dtcm_buf[kDtcmBytes];
alignas(32) DMAMEM uint8_t g_ocram_buf[kOcramBytes];

IntervalTimer g_timer;
bool g_timer_on = false;
volatile uint32_t g_fires = 0;
uint32_t g_body_cycles = 0;

FASTRUN void on_tick() {
  const uint32_t t0 = ARM_DWT_CYCCNT;
  while (static_cast<uint32_t>(ARM_DWT_CYCCNT - t0) < g_body_cycles) {
  }
  g_fires = g_fires + 1;
}
}  // namespace

void serial_begin(uint32_t) {
  Serial.begin(0);  // USB CDC: the baud rate is ignored; do not wait for a host
}

void start(void (*bench_main)()) { bench_main(); }  // setup() context; never returns

void idle() { yield(); }

void init() {
  ARM_DEMCR |= ARM_DEMCR_TRCENA;
  ARM_DWT_CTRL |= ARM_DWT_CTRL_CYCCNTENA;
  // Region buffers are static; nothing to allocate.
}

uint32_t cpu_hz() { return F_CPU_ACTUAL; }

const char* board_name() { return "teensy41"; }

const char* chip_info() { return "imxrt1062"; }

bool region_supported(Region r) {
  return r == Region::Flash || r == Region::Dtcm || r == Region::Ocram;
}

uint8_t* region_buffer(Region r, size_t* capacity) {
  switch (r) {
    case Region::Dtcm:
      if (capacity) *capacity = kDtcmBytes;
      return g_dtcm_buf;
    case Region::Ocram:
      if (capacity) *capacity = kOcramBytes;
      return g_ocram_buf;
    default:
      if (capacity) *capacity = 0;
      return nullptr;
  }
}

// Disturbance: a PIT-based IntervalTimer whose callback busy-waits body_cycles and counts its
// fires. There is a single core, so Other is unsupported.
bool disturbance_start(uint32_t rate_hz, uint32_t body_cycles, Core core) {
  if (g_timer_on) disturbance_stop();
  g_fires = 0;
  if (core == Core::Other) return false;
  if (rate_hz == 0) return true;
  if (rate_hz > 1000000) return false;
  g_body_cycles = body_cycles;
  g_timer_on = g_timer.begin(on_tick, 1000000.0f / static_cast<float>(rate_hz));
  return g_timer_on;
}

void disturbance_stop() {
  if (!g_timer_on) return;
  g_timer.end();
  g_timer_on = false;
}

uint32_t disturbance_fires() { return g_fires; }

}  // namespace port
#endif  // ARDUINO_TEENSY41
