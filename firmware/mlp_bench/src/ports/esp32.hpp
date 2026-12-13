// ESP32 board header. Included only via port.hpp.
#pragma once
#include <esp_cpu.h>

// `const` data already lives in flash (DROM) on the ESP32, so no attribute is needed.
#ifndef MLPB_FLASH
#define MLPB_FLASH
#endif

namespace port {

// CCOUNT register read. The memory clobbers keep the compiler from moving loads/stores
// of the timed work across the read.
inline uint32_t cycles() {
  __asm__ __volatile__("" ::: "memory");
  uint32_t c = static_cast<uint32_t>(esp_cpu_get_cycle_count());
  __asm__ __volatile__("" ::: "memory");
  return c;
}

// Stack size and core for the bench task created in main.cpp.
constexpr uint32_t kBenchStackBytes = 16384;
constexpr int kBenchCore = 1;

}  // namespace port
