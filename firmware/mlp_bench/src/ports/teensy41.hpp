// Teensy 4.1 (i.MX RT1062, Cortex-M7) board header. Included only via port.hpp.
#pragma once
#include <Arduino.h>  // imxrt.h (DWT registers), PROGMEM, FASTRUN, DMAMEM

// Plain `const` arrays are copied into RAM at boot on the Teensy 4; PROGMEM keeps them in
// flash (QSPI, read through the D-cache).
#ifndef MLPB_FLASH
#define MLPB_FLASH PROGMEM
#endif

// Teensy 4 code already runs from ITCM by default (the startup code copies all of .text
// there unless a function is tagged FLASHMEM). FASTRUN is chosen anyway so the BatchFns stay
// in ITCM by intent, not by default, if the linker default ever changes; it costs nothing.
#define MLPB_FAST_CODE FASTRUN
// Where the timed code and its out-of-line callees live (reported in HELLO flags), from
// the linked ELF: expf/erff/tanhf are at ITCM addresses; the FPv5 FPU does float mul/add/div
// and roundf inline, so no soft-float helper (__aeabi_f*) is linked.
#define MLPB_CODE_PLACEMENT "fast_code=itcm,libm=itcm,softfloat=none"

namespace port {

// DWT cycle counter (enabled in init()). The memory clobbers keep the compiler from moving
// loads/stores of the timed work across the read.
inline uint32_t cycles() {
  __asm__ __volatile__("" ::: "memory");
  const uint32_t c = ARM_DWT_CYCCNT;
  __asm__ __volatile__("" ::: "memory");
  return c;
}

}  // namespace port
