// Board abstraction for the MLP benchmark. Exactly one board header is included below;
// it defines port::cycles() (always inline) and MLPB_FLASH. Include this header before
// any generated mlpb_*.hpp header so MLPB_FLASH takes the board's value.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace port {

enum class Region : uint8_t { Flash, Ram, Dtcm, Ocram };
enum class Core : uint8_t { Same, Other };

void init();  // clocks, radios off, pin to bench core, watchdog
inline uint32_t cycles();  // defined in the board header
uint32_t cpu_hz();
const char* board_name();  // "esp32" | "teensy41"
const char* chip_info();   // no spaces
bool region_supported(Region r);
uint8_t* region_buffer(Region r, size_t* capacity);  // nullptr for Flash
bool disturbance_start(uint32_t rate_hz, uint32_t body_cycles, Core core);
void disturbance_stop();
uint32_t disturbance_fires();

}  // namespace port

#if defined(ARDUINO_TEENSY41)
#include "ports/teensy41.hpp"
#elif defined(ESP32)
#include "ports/esp32.hpp"
#else
#error "mlp_bench: unsupported board"
#endif
