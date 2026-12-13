// MLP latency benchmark firmware entry point. Board specifics live in the port.
#include <Arduino.h>

#include "port.hpp"
#include "protocol.hpp"

namespace {

void bench_main() {
  port::init();
  protocol::calibrate();
  for (;;) {
    protocol::poll();
    port::idle();  // between commands only; commands themselves run without yielding
  }
}

}  // namespace

void setup() {
  port::serial_begin(921600);
  port::start(bench_main);  // does not return
}

void loop() {}
