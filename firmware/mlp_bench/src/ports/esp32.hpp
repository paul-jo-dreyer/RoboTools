// ESP32 board header. Included only via port.hpp.
#pragma once
#include <esp_attr.h>
#include <esp_cpu.h>

// `const` data already lives in flash (DROM) on the ESP32, so no attribute is needed.
#ifndef MLPB_FLASH
#define MLPB_FLASH
#endif

// Timed code (every BatchFn, with its kernel inlined) runs from internal IRAM so its
// timing does not depend on the flash-cache layout (ruling R12). libm and libgcc
// soft-float helpers stay where the toolchain puts them.
#define MLPB_FAST_CODE IRAM_ATTR
// Where the timed code and its out-of-line callees live (reported in HELLO flags). Taken
// from firmware.map: expf/erff/tanhf/roundf (libm) and __divsf3 (libgcc) in flash
// (.flash.text); the FPU does mul/add/madd inline, and the ROM __mulsf3/__addsf3 are unused
// by the timed code.
#define MLPB_CODE_PLACEMENT "fast_code=iram,libm=flash,divsf3=flash"

namespace port {

// CCOUNT register read. The memory clobbers keep the compiler from moving loads/stores
// of the timed work across the read.
inline uint32_t cycles() {
  __asm__ __volatile__("" ::: "memory");
  uint32_t c = static_cast<uint32_t>(esp_cpu_get_cycle_count());
  __asm__ __volatile__("" ::: "memory");
  return c;
}

}  // namespace port
