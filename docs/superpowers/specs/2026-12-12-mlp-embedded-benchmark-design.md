# MLP Forward-Pass Benchmark on Embedded Hardware — Design

Date: 2026-12-12
Status: draft, awaiting approval

Note: the repo architecture referenced below (agreed in conversation
2026-12-12) is summarised in §1 and §8; it is not yet documented elsewhere
in the repo.

## 1. Intent

Measure what one forward pass of a small MLP costs on microcontrollers, as a
full latency distribution rather than an average, so that:

1. **Control design** can be done against known compute budgets ("a 2x128
   ReLU policy runs at p99.9 = X µs on board B, so a Y Hz loop has Z%
   headroom").
2. **Hardware selection** is grounded in numbers ("the classic ESP32 can't
   hold a 2x256 float policy in RAM; an S3 or a Teensy can").
3. **Sim-to-real** gaps close early: the measured latency/jitter
   distributions are exported in a form the simulator can sample from to
   inject realistic per-step delays.

This is the first real component of the RoboTools repo and must follow the
agreed repo architecture (C++ core standalone and header-only where
firmware-safe; firmware in a separate PlatformIO project; Python on the host
for orchestration and analysis).

## 2. Goals, non-goals, anti-goals

**Goals**
- Per-pass timing of every configuration in the test matrix (§4) on both
  boards on hand.
- Two measurement variants: pure isolation, and a fixed sweep of injected
  hardware interrupts.
- Compare float32 against int8 quantized inference, including a
  SIMD-optimized int8 kernel where one exists (Teensy / CMSIS-NN).
- Three outputs (§7): raw data, a human-readable report, and a latency
  model file for the simulator.
- Adding a new board later (e.g. ESP32-S3) costs a PlatformIO environment
  plus one port file, not changes to the benchmark logic.

**Non-goals (for now)**
- ESP32-S3 and ESP-NN (the design must leave room for them).
- Double precision.
- 3-hidden-layer networks (dropped by the user in favour of the float vs int8
  axis).
- A fixed-rate control-loop variant (release jitter / deadline overrun);
  back-to-back passes only.
- The simulator-side latency injection itself. Only its input file format is
  fixed here.
- Compiler optimization level as a test variable.
- Training or accuracy of real policies; weights are random.

**Anti-goals (would make this a failure even if it "works")**
- Logging, serial I/O, or other bookkeeping leaking into the timed region.
- Reporting only averages; tail latency is the point.
- Drawing an int8 conclusion from an unfairly slow int8 kernel.
- Numbers silently distorted by clock scaling, Wi-Fi/BT, watchdogs, or
  cache warm-up.
- A harness that only works for these two boards.

## 3. Hardware

| | ESP32 (detected over USB) | Teensy 4.1 |
|---|---|---|
| Chip | ESP32-D0WD-V3 rev 3.1, devkit w/ CP2102 (`/dev/ttyUSB0`) | NXP i.MX RT1062 |
| CPU | 2x Xtensa LX6 @ 240 MHz | 1x Cortex-M7 @ 600 MHz |
| FPU | single precision only | single + double |
| RAM | 520 KB SRAM, no PSRAM (~160–200 KB realistically usable for a static weight buffer) | 512 KB TCM (ITCM/DTCM) + 512 KB OCRAM |
| Flash | 4 MB, 32 KB cache | 8 MB, 32 KB cache |
| Cycle counter | `esp_cpu_get_cycle_count()` (per-core, 32-bit) | `ARM_DWT_CYCCNT` |
| PlatformIO env | `esp32dev` (platform installed) | `teensy41` (platform **not yet installed**) |

## 4. Test matrix

**Network**: `in(32) -> Dense(H) -> act -> Dense(H) -> act -> Dense(8)`, linear
output. Input/output sizes 32→8 are a placeholder representative of a
robot policy; they must be single constants so they are easy to change.

| Axis | Values |
|---|---|
| Hidden shape | 2x64, 2x128, 2x256 |
| Activation | ReLU, GELU (exact, `erf`-based, matching PyTorch `nn.GELU()` default), sigmoid, tanh |
| Number format / kernel | `f32-portable`, `i8-portable`, `i8-cmsisnn` (Teensy only) |
| Weight placement | ESP32: `ram`, `flash`. Teensy: `dtcm`, `ocram`, `flash` |
| Disturbance | `none`, or ISR rate {1, 10, 50 kHz} × ISR body {1, 5, 20 µs} × core {same, other (ESP32 only)} |

Approximate float32 weight sizes (32→8 I/O): 2x64 ≈ 27 KB, 2x128 ≈ 87 KB,
2x256 ≈ 305 KB. int8 is ~¼ of that (2x256 ≈ 76 KB).

Rules:
- Weights depend only on shape and format, not activation, so one weight
  set per (shape, format) is shared across activations.
- A placement that doesn't fit is **reported as "does not fit"**, not
  silently skipped (e.g. f32 2x256 in ESP32 RAM). That fact is itself a
  result.
- Disturbance combinations whose duty cycle (rate × body) exceeds 50% are
  skipped (e.g. 50 kHz × 20 µs = 100%). *[Builder's call, made in design;
  threshold may be tuned.]*
- The ISR body is a calibrated busy-wait of N cycles so its cost is
  controlled and board-independent in µs.

## 5. Measurement method

Per configuration:

1. Load/position weights for the requested placement (copying from flash
   into a static RAM buffer for RAM placements is acceptable).
2. Configure the disturbance timer (or none).
3. Preload an input set: 256 seeded standard-normal input vectors held in
   RAM (32 KB as float). Pass *i* uses input *i mod 256*, so timing that
   depends on input values (libm fast paths in `expf`/`tanhf`/`erff`) shows up in
   the distribution instead of every pass taking an identical path. The
   same input set is a shared fixture, so it is reproducible. *[Builder's
   call, made in design.]*
4. Warm-up: run and discard a number of passes (default 50) to fill caches.
5. Timed batches: for each pass, read the cycle counter at the boundaries
   below and store the deltas in preallocated RAM buffers.
   **Nothing else happens inside the batch.** Default batch size 1000.
   Every pass takes float input and produces float output, as on the robot:
   - `t0` → quantize float input to int8 → `t1` → int8 kernel → `t2` →
     dequantize int8 output to float → `t3`.
   - Stored per pass: **`end_to_end = t3 − t0`** and **`kernel = t2 − t1`**.
   - For float32 kernels there is no conversion; both values are the
     forward pass (kernel = end_to_end, minus counter-read overhead).
   - **Headline numbers, the float-vs-int8 speedup and the sim latency model
     all use `end_to_end`** (the cost the control loop actually pays);
     `kernel` is reported alongside it. *(Decided with the user.)*
6. Between batches: stop timing, stream the buffers to the host.
7. Repeat batches until the configured sample count is reached (default
   10,000 per configuration, enough to resolve p99.9; configurable).
8. Record the number of disturbance ISRs that actually fired, as a sanity
   check.

The user's original idea was to average 10 passes per batch and log between
batches. The design keeps the "log only in the break" isolation but stores
**every pass individually**; averages can still be computed on the host,
while the tail is preserved.

Timing overhead: measure an empty timed region at startup and record it in
the metadata (report both raw and overhead-corrected numbers).

Environment controls:
- Fixed CPU clock (ESP32 240 MHz, no dynamic frequency scaling; Teensy
  600 MHz stock, no overclock). Record actual clock in metadata.
- ESP32: Wi-Fi and BT not started; benchmark task pinned to core 1;
  task watchdog must not fire during long batches (feed/yield between
  batches or disable it for core 1).
- ESP32 disturbance on "same core" = ISR allocated on core 1; "other core"
  = ISR allocated on core 0. ISR handlers in IRAM.
- Teensy: single core, disturbance via `IntervalTimer` (or equivalent).
- Correctness check per network on device: run a small fixed set of test
  inputs through the kernel and send outputs back, so the host can verify
  the device computes what the reference computes (§6).

## 6. Kernels and quantization

All kernels are header-only C++ in `cpp/include/robotools/nn/`, templated on
shape, with **no heap allocation and no exceptions**, compilable both for
the host (tests) and for firmware.

- **f32-portable**: plain C++ dense + activation loops. Activations use
  `expf`, `tanhf`, `erff` from libm (float versions only — never `double`
  math on the ESP32).
- **i8-portable**: plain C++ implementing standard TFLite-Micro-style int8
  inference: int8 weights, int8 activations with zero points, int32
  accumulators and bias, requantization by fixed-point multiplier + shift.
  ReLU is a clamp; sigmoid, tanh and GELU are 256-entry int8→int8 lookup
  tables generated on the host.
- **i8-cmsisnn** (Teensy only): the same int8 math, but dense layers via
  CMSIS-NN's `fully_connected_s8` (uses Cortex-M7 DSP SIMD such as
  `SMLAD`). Activation LUTs shared with i8-portable. Must produce
  bit-identical outputs to i8-portable for the same inputs; that is the
  test that the two int8 kernels are comparable.

Quantization: post-training, symmetric per-output-channel int8 weights,
activation ranges calibrated on a seeded set of representative inputs
(standard normal). The exact granularity (per-channel vs per-tensor) must be
something CMSIS-NN supports, so it may be adjusted to match.

Accuracy: for every int8 configuration, report output error vs the float32
reference on the test inputs (max absolute error and relative RMS). A
speedup is only meaningful alongside this number.

Weights: generated on the host with a fixed seed using PyTorch's default
`nn.Linear` initialization distribution, so magnitudes are realistic and
denormals are avoided. Emitted as C headers (float and quantized). The
reference forward pass (float, and the expected int8 outputs) is computed on
the host and stored as shared fixtures in `test_data/`.

## 7. Outputs

1. **Raw data**: one CSV per board sweep, one row per timed pass, columns
   at minimum: board, shape, activation, kernel, placement, disturbance
   (rate, body, core), batch index, input index, end-to-end cycles and µs,
   kernel cycles and µs. Accompanied by a metadata
   JSON: chip model/revision, clock, compiler and framework versions, build
   flags, git commit, timing overhead, ISR fire counts, "does not fit"
   entries, accuracy results.
2. **Report**: generated from the raw data. Per configuration: min, median,
   p99, p99.9, max (µs and cycles), max safe loop rate at a configurable
   headroom (default: p99.9 ≤ 50% of the loop period), and int8 error.
   Plots at minimum: latency vs shape per kernel/activation; isolation vs
   disturbance inflation; float vs int8 speedup; board comparison.
   Format (Markdown + PNG, or HTML) is the builder's choice.
3. **Latency model for the simulator**: one JSON file per board containing,
   for each configuration, the empirical **end-to-end** distribution as a fixed set of
   quantiles (e.g. 0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9, 100) plus
   sample count and the configuration keys. Schema is versioned. A tiny
   Python sampler (draw a delay by inverse-CDF interpolation over the
   quantiles) is in scope; plugging it into a simulator is not.

## 8. Layout and tooling

Follows the agreed repo architecture:

```
cpp/
  include/robotools/nn/     # header-only f32 + i8 kernels, LUT activation
  tests/                    # host tests (ctest) against test_data/ fixtures
firmware/mlp_bench/
  platformio.ini            # envs: esp32dev, teensy41 (CMSIS-NN only here)
  src/                      # benchmark runner (board-agnostic)
  src/ports/                # esp32.*, teensy41.*: cycle counter, timer ISR,
                            # core pinning, placement attributes
tools/bench/                # Python: weight gen, quantization, header
                            # emission, flash, serial capture, report, model
test_data/                  # shared fixtures (weights, inputs, reference outputs)
CMakeLists.txt, CMakePresets.json   # minimal: just enough for host tests
pyproject.toml              # moved to repo root from RoboTools/RoboTools/
```

- Port interface (the only board-specific code): read cycle counter; get
  clock frequency; start/stop disturbance timer at (rate, body, core);
  pin benchmark to a core; place a buffer in a named memory region.
- The benchmark matrix lives in **one config file** read by the host
  tooling; a full sweep for one board is a single command.
- Both boards use the Arduino framework under PlatformIO (ESP-IDF APIs are
  still callable on the ESP32) so the runner code is shared. *[Builder's
  call, made in design.]*
- Firmware should contain all configurations for its board in one image
  where flash allows (weights are shared across activations, so total
  weight data is well under both boards' flash), with the host selecting
  configurations over serial, so a sweep does not require reflashing per
  configuration.
- Compiler optimization: `-O2` on both boards, recorded in metadata.

The existing `src/numerical_methods/` tree and the nested
`RoboTools/RoboTools/` uv project predate the architecture; only the
`pyproject.toml` move is in scope here, the rest is untouched.

## 9. Success criteria

- One command per board runs the full matrix and produces all three outputs.
- f32 kernel outputs on device match the host reference to within float
  rounding; i8-portable and i8-cmsisnn outputs are bit-identical to each
  other and to the host int8 reference.
- Repeatability: running the isolation sweep twice gives medians within a
  few percent per configuration.
- ISR fire counts match the requested rate × run duration.
- Adding a third board is demonstrably a new env + port file (verified by
  review of the code boundary, not by buying a board).

## 10. Approaches considered

**Kernels (the main build decision)**
- A. Own portable kernels only — fairest comparison, but understates int8 on
  the Teensy because plain C int8 loops rarely use the M7's DSP SIMD.
- B. Vendor libraries only (CMSIS-NN, ESP-NN) — best-case int8, but float
  paths aren't comparable and ESP-NN has little for the classic ESP32.
- **C. Both, kernel as a test axis — chosen by the user.** Portable f32 and
  i8 everywhere, plus CMSIS-NN i8 on the Teensy; ESP-NN can join when an S3
  is added.

**Timing granularity**
- Average of 10 passes per batch (user's initial idea) vs **per-pass timing
  with logging between batches (chosen)** — same isolation, keeps the tail.

**Variants**
- **Isolation + interrupt sweep (user's choice).** A fixed-rate control-loop
  variant was considered and left out of scope.

## 11. Left to the builder

- Serial protocol (text vs binary, framing) and baud rate for the ESP32's
  CP2102 (921600 suggested).
- Exact warm-up count, batch size and sample count defaults (values above
  are starting points).
- Report format and plotting library.
- How RAM placement is realised on each board (static buffer + copy,
  linker section attributes, FlexRAM configuration on the Teensy), as long
  as "does not fit" is reported honestly.
- CMSIS-NN version and how it is pulled into PlatformIO.
- Whether the host reference uses NumPy alone or cross-checks against
  PyTorch.
