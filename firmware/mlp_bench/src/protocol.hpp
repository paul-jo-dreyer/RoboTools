// Serial wire protocol: line reader, parser and command handlers.
#pragma once
#include <stdint.h>

namespace protocol {

// Measures the timer overhead (median empty cycles() delta); call once at boot.
void calibrate();
// Polls the serial port; dispatches one command per complete line. Never blocks.
void poll();

}  // namespace protocol
