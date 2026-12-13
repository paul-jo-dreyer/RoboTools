#if defined(ESP32)
#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_task_wdt.h>
#include <stdio.h>

#include "port.hpp"

namespace port {

namespace {
char g_chip[48];
uint8_t* g_ram_buf = nullptr;
size_t g_ram_cap = 0;
// Heap left free after the RAM placement buffer is taken (serial driver, FreeRTOS, etc).
constexpr size_t kRamReserve = 32 * 1024;
constexpr uint32_t kBenchStackBytes = 16384;
constexpr BaseType_t kBenchCore = 1;

void (*g_bench_main)() = nullptr;

void bench_task(void*) {
  g_bench_main();
  vTaskDelete(nullptr);  // bench_main is not expected to return
}

// One-time allocation of the largest internal block minus a reserve; never freed, so the
// capacity reported by region_buffer(Ram) is fixed from boot.
void alloc_ram_region() {
  const uint32_t caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
  const size_t largest = heap_caps_get_largest_free_block(caps);
  const size_t want = largest > kRamReserve ? (largest - kRamReserve) & ~size_t{15} : 0;
  if (want) {
    g_ram_buf = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, want, caps));
    g_ram_cap = g_ram_buf ? want : 0;
  }
}
}  // namespace

void serial_begin(uint32_t baud) {
  Serial.setRxBufferSize(1024);  // must precede begin()
  Serial.begin(baud);
}

void start(void (*bench_main)()) {
  g_bench_main = bench_main;
  xTaskCreatePinnedToCore(bench_task, "mlp_bench", kBenchStackBytes, nullptr,
                          configMAX_PRIORITIES - 2, nullptr, kBenchCore);
  vTaskDelete(nullptr);  // the Arduino loop task (caller of setup) is not needed
}

void idle() { vTaskDelay(1); }

void init() {
  // Radios: this firmware never includes WiFi.h or BT, so neither library is linked and
  // the radios are never started. Calling btStop() would pull the BT controller in, so
  // nothing is done here.

  // The caller (bench task) is pinned to core 1 by start() above.
  // It busy-runs during RUN without yielding, so make sure neither it nor the core-1 idle
  // task is subscribed to the task watchdog (with the stock Arduino sdkconfig neither is;
  // checking first avoids the "task not found" error log from esp_task_wdt_delete).
  TaskHandle_t idle1 = xTaskGetIdleTaskHandleForCore(1);
  if (esp_task_wdt_status(nullptr) == ESP_OK) esp_task_wdt_delete(nullptr);
  if (esp_task_wdt_status(idle1) == ESP_OK) esp_task_wdt_delete(idle1);

  // getChipRevision() is major * 100 + minor on IDF 5 (e.g. 301 -> v3.1).
  const unsigned rev = ESP.getChipRevision();
  snprintf(g_chip, sizeof(g_chip), "%s-v%u.%u", ESP.getChipModel(), rev / 100, rev % 100);
  for (char* p = g_chip; *p; ++p) {
    if (*p == ' ') *p = '_';
  }

  alloc_ram_region();  // last, so the capacity reflects the settled boot heap
}

uint32_t cpu_hz() { return static_cast<uint32_t>(getCpuFrequencyMhz()) * 1000000u; }

const char* board_name() { return "esp32"; }

const char* chip_info() { return g_chip; }

bool region_supported(Region r) { return r == Region::Flash || r == Region::Ram; }

uint8_t* region_buffer(Region r, size_t* capacity) {
  if (r != Region::Ram) {
    if (capacity) *capacity = 0;
    return nullptr;
  }
  if (capacity) *capacity = g_ram_cap;
  return g_ram_buf;
}

// Disturbance (timer ISR / other-core load) is implemented with the RUN command (Task 9).
bool disturbance_start(uint32_t, uint32_t, Core) { return false; }
void disturbance_stop() {}
uint32_t disturbance_fires() { return 0; }

}  // namespace port
#endif  // ESP32
