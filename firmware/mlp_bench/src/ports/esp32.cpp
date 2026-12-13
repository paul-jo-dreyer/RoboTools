#if defined(ESP32)
#include <Arduino.h>
#include <driver/gptimer.h>
#include <esp_attr.h>
#include <esp_heap_caps.h>
#include <esp_task_wdt.h>
#include <stdio.h>

#include "port.hpp"

namespace port {

namespace {
char g_chip[48];
uint8_t* g_ram_buf = nullptr;
size_t g_ram_cap = 0;
// Internal heap that must stay free (summed over all heap regions) after the RAM placement
// buffer is taken: serial driver, FreeRTOS objects, disturbance helper tasks.
constexpr size_t kRamReserve = 32 * 1024;
constexpr uint32_t kBenchStackBytes = 16384;
constexpr BaseType_t kBenchCore = 1;

void (*g_bench_main)() = nullptr;

void bench_task(void*) {
  g_bench_main();
  vTaskDelete(nullptr);  // bench_main is not expected to return
}

// One-time allocation of (almost) the whole largest internal block, never freed, so the
// capacity reported by region_buffer(Ram) is fixed from boot. The ESP32's internal heap is
// split over several regions; the largest block is the ~111 KB region at 0x3FFE4000, and
// the reserve is left in the other regions, so the block itself is taken nearly whole
// (bounded so that kRamReserve stays free in total).
void alloc_ram_region() {
  const uint32_t caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
  const size_t largest = heap_caps_get_largest_free_block(caps);
  const size_t total = heap_caps_get_free_size(caps);
  size_t want = total > kRamReserve ? total - kRamReserve : 0;
  if (want > largest) want = largest;
  want &= ~size_t{15};
  // The aligned allocator needs a little headroom inside the block; back off until it fits.
  while (want >= 1024) {
    g_ram_buf = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, want, caps));
    if (g_ram_buf) break;
    want -= 64;
  }
  g_ram_cap = g_ram_buf ? want : 0;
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

// ---------------------------------------------------------------------------------------
// Disturbance: a gptimer alarm (1 MHz resolution, auto-reload) whose ISR busy-waits
// body_cycles on CCOUNT and counts its fires. An interrupt is allocated on the core that
// registers it, so the timer is created, enabled and started from a short helper task
// pinned to the target core (core 1 = the bench core for Same, core 0 for Other), and torn
// down (stop, disable, delete) from a helper on that same core.
namespace {
constexpr uint32_t kTimerHz = 1000000;
constexpr uint32_t kHelperStackBytes = 4096;

gptimer_handle_t g_timer = nullptr;
BaseType_t g_timer_core = 0;
DRAM_ATTR volatile uint32_t g_fires = 0;
DRAM_ATTR uint32_t g_body_cycles = 0;

bool IRAM_ATTR on_alarm(gptimer_handle_t, const gptimer_alarm_event_data_t*, void*) {
  const uint32_t t0 = esp_cpu_get_cycle_count();
  while (static_cast<uint32_t>(esp_cpu_get_cycle_count() - t0) < g_body_cycles) {
  }
  g_fires = g_fires + 1;
  return false;  // no task woken
}

struct HelperJob {
  bool (*fn)(void*);
  void* arg;
  bool ok;
  SemaphoreHandle_t done;
};

void helper_task(void* p) {
  auto* job = static_cast<HelperJob*>(p);
  job->ok = job->fn(job->arg);
  xSemaphoreGive(job->done);
  vTaskDelete(nullptr);
}

// Runs fn(arg) in a task pinned to `core` and waits for it. The caller blocks on a
// semaphore, so the helper runs even when it shares core 1 with the bench task.
bool run_on_core(BaseType_t core, bool (*fn)(void*), void* arg) {
  StaticSemaphore_t sem_buf;
  HelperJob job{fn, arg, false, xSemaphoreCreateBinaryStatic(&sem_buf)};
  if (xTaskCreatePinnedToCore(helper_task, "mlpb_dist", kHelperStackBytes, &job,
                              configMAX_PRIORITIES - 1, nullptr, core) != pdPASS) {
    vSemaphoreDelete(job.done);
    return false;
  }
  xSemaphoreTake(job.done, portMAX_DELAY);
  vSemaphoreDelete(job.done);
  return job.ok;
}

// How far create_timer got, so teardown only undoes completed steps (a call in the wrong
// state would make the driver log an error over the protocol UART).
enum class TimerStage : uint8_t { None, Created, Enabled, Running };
TimerStage g_stage = TimerStage::None;

void delete_timer() {
  if (g_stage == TimerStage::Running) gptimer_stop(g_timer);
  if (g_stage >= TimerStage::Enabled) gptimer_disable(g_timer);
  if (g_stage >= TimerStage::Created) gptimer_del_timer(g_timer);
  g_stage = TimerStage::None;
  g_timer = nullptr;
}

bool create_timer(void* period_ticks) {
  gptimer_config_t cfg = {};
  cfg.clk_src = GPTIMER_CLK_SRC_DEFAULT;
  cfg.direction = GPTIMER_COUNT_UP;
  cfg.resolution_hz = kTimerHz;
  if (gptimer_new_timer(&cfg, &g_timer) != ESP_OK) {
    g_timer = nullptr;
    return false;
  }
  g_stage = TimerStage::Created;
  gptimer_event_callbacks_t cbs = {};
  cbs.on_alarm = on_alarm;
  gptimer_alarm_config_t alarm = {};
  alarm.alarm_count = *static_cast<uint32_t*>(period_ticks);
  alarm.reload_count = 0;
  alarm.flags.auto_reload_on_alarm = 1;
  // Callbacks are registered (interrupt allocated on this core) before enable.
  bool ok = gptimer_register_event_callbacks(g_timer, &cbs, nullptr) == ESP_OK &&
            gptimer_set_alarm_action(g_timer, &alarm) == ESP_OK;
  if (ok && (ok = gptimer_enable(g_timer) == ESP_OK)) g_stage = TimerStage::Enabled;
  if (ok && (ok = gptimer_start(g_timer) == ESP_OK)) g_stage = TimerStage::Running;
  if (!ok) delete_timer();
  return ok;
}

bool destroy_timer(void*) {
  delete_timer();
  return true;
}
}  // namespace

bool disturbance_start(uint32_t rate_hz, uint32_t body_cycles, Core core) {
  if (g_timer) disturbance_stop();  // never leave a timer from an earlier RUN behind
  g_fires = 0;
  if (rate_hz == 0) return true;  // no disturbance
  if (rate_hz > kTimerHz) return false;
  uint32_t period = (kTimerHz + rate_hz / 2) / rate_hz;
  g_body_cycles = body_cycles;
  g_timer_core = core == Core::Same ? kBenchCore : (kBenchCore == 1 ? 0 : 1);
  return run_on_core(g_timer_core, create_timer, &period);
}

void disturbance_stop() {
  if (!g_timer) return;
  run_on_core(g_timer_core, destroy_timer, nullptr);
}

uint32_t disturbance_fires() { return g_fires; }

}  // namespace port
#endif  // ESP32
