// MLP latency benchmark firmware entry point.
#include <Arduino.h>

#include "port.hpp"
#include "protocol.hpp"

namespace {

[[noreturn]] void bench_loop() {
  port::init();
  protocol::calibrate();
  for (;;) {
    protocol::poll();
#if defined(ESP32)
    vTaskDelay(1);  // idle between commands; commands themselves run without yielding
#endif
  }
}

#if defined(ESP32)
void bench_task(void*) { bench_loop(); }
#endif

}  // namespace

void setup() {
  Serial.setRxBufferSize(1024);
  Serial.begin(921600);
#if defined(ESP32)
  // The bench runs in its own task pinned to core 1; loop() deletes itself.
  xTaskCreatePinnedToCore(bench_task, "mlp_bench", port::kBenchStackBytes, nullptr,
                          configMAX_PRIORITIES - 2, nullptr, port::kBenchCore);
#else
  bench_loop();
#endif
}

void loop() {
#if defined(ESP32)
  vTaskDelete(nullptr);
#endif
}
