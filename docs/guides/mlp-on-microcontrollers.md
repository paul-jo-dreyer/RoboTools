---
title: "MLP inference on microcontrollers: ESP32 measurements"
date: 2026-12-13
tags:
  - esp32
  - mlp
  - int8
  - interrupts
---

# MLP inference on microcontrollers: ESP32 measurements

Scope: ESP32-D0WD-V3 at 240 MHz, GCC 14.2 `-O2`, timed code in IRAM, libm in flash. Networks are 32 → H → H → 8 MLPs, written 2×H. Times are end-to-end per forward pass (int8 includes input quantize and output dequantize), taken from [run 20261213T085902Z of 2026-12-13](../experiments/esp32-mlp-2026-12-13/index.md) unless a line says otherwise. That run measured each configuration for at most 3 s, so n runs from 72 to 10,000 passes per configuration; where a figure rests on n < 1,000, the text says so.

## Weights above the 32 KiB flash cache run up to 23.9× slower from flash than from RAM

The ESP32 has a 32 KiB flash cache per core. That size comes from Espressif's documentation, not from this sweep; the measurements are consistent with it. Weight-matrix sizes follow from the layer shapes (4 B per float32 weight, 1 B per int8 weight, biases excluded; 1 KiB = 1,024 B). Ranges span the four activations ([isolation table](../experiments/esp32-mlp-2026-12-13/index.md#isolation-time-per-pass)):

| Network | Weight matrices | Flash p50 | RAM p50 | Flash / RAM |
|---|---:|---:|---:|---:|
| int8 2×128 | 21.0 KiB | 1.27–1.33 ms | 1.27 ms | 1.00–1.05× |
| float32 2×64 | 26.0 KiB | 150–374 µs | 150–339 µs | 1.00–1.15× |
| int8 2×256 | 74.0 KiB | 14.3–14.4 ms | 4.17 ms | 3.43–3.45× |
| float32 2×128 | 84.0 KiB | 11.2–12.0 ms | 0.47–0.85 ms | 14.2–23.9× |

Float32 2×128 from flash has n = 249–266 per configuration and int8 2×256 has n = 208–209 from flash and 719 from RAM; the other rows have n ≥ 2,000.

The 23.9× is float32 2×128 with ReLU: 11.24 ms from flash, 0.471 ms from RAM. Flash times differ by 7% across activations while RAM times differ by 1.8×, so the ratio is largest for the cheapest activation.

Below the cache size, flash still widens the tail. Float32 2×64 ReLU has the same p50 (150.3 µs) from both, but p99.9 is 170.0 µs from flash against 154.2 µs from RAM, and the maximum is 729.8 µs against 154.3 µs (n = 10,000 each).

## Portable int8 is 1.3–2.9× slower than float32 in RAM, and is the only way to hold 2×256 in RAM

When both fit in RAM, int8 loses at every size and activation. The gap is widest with ReLU, where float32 is cheapest ([int8 vs float table](../experiments/esp32-mlp-2026-12-13/index.md#int8-vs-float-isolation-e2e-p50)):

| Network | Activation | float32 p50 | int8 p50 | int8 / float32 |
|---|---|---:|---:|---:|
| 2×64 | ReLU | 150.3 µs | 438.9 µs | 2.92× |
| 2×64 | GELU | 249.8 µs | 438.4 µs | 1.76× |
| 2×64 | sigmoid | 313.0 µs | 438.4 µs | 1.40× |
| 2×64 | tanh | 338.7 µs | 438.4 µs | 1.29× |
| 2×128 | ReLU | 471.2 µs | 1,272.4 µs | 2.70× |
| 2×128 | GELU | 672.5 µs | 1,271.4 µs | 1.89× |
| 2×128 | sigmoid | 800.7 µs | 1,271.4 µs | 1.59× |
| 2×128 | tanh | 847.4 µs | 1,271.4 µs | 1.50× |

Float32 2×256 needs 305,184 B; the RAM placement has 110,512 B ([what does not fit](../experiments/esp32-mlp-2026-12-13/index.md#what-does-not-fit)). It runs only from flash, in 39.3–41.6 ms (n = 72–76). Int8 2×256 fits in RAM and runs in 4.17 ms (n = 719), 9.4–10.0× faster. At 2×128 with both in flash, int8 is 8.8–9.4× faster than float32.

Int8 output error against the float reference is 0.0035–0.0108 max absolute and 0.4–2.3% relative RMS.

## Activation choice changes float32 cost by up to 2.25×; int8 cost in RAM changes by about 0.1%

RAM placement, p50; int8 2×256 has n = 719 per configuration, the other rows 2,000–10,000 ([isolation table](../experiments/esp32-mlp-2026-12-13/index.md#isolation-time-per-pass)):

| Network | ReLU | GELU | sigmoid | tanh | Slowest / ReLU |
|---|---:|---:|---:|---:|---:|
| float32 2×64 | 150.3 µs | 249.8 µs | 313.0 µs | 338.7 µs | 2.25× |
| float32 2×128 | 471.2 µs | 672.5 µs | 800.7 µs | 847.4 µs | 1.80× |
| int8 2×64 | 438.9 µs | 438.4 µs | 438.4 µs | 438.4 µs | 1.00× |
| int8 2×128 | 1,272.4 µs | 1,271.4 µs | 1,271.4 µs | 1,271.4 µs | 1.00× |
| int8 2×256 | 4,172.0 µs | 4,169.8 µs | 4,169.9 µs | 4,169.9 µs | 1.00× |

Float32 GELU, sigmoid and tanh call libm (`erff`, `expf`, `tanhf`) per hidden unit. Int8 applies GELU, sigmoid and tanh through a 256-entry lookup table and ReLU through the requantize clamp (`tools/bench/mlpbench/quantize.py`). From flash, int8 2×128 GELU and tanh take 1,330.8 µs against 1,271.4–1,272.4 µs for ReLU and sigmoid, 4.7% more.

## Each same-core interrupt costs 2.2–3.8 µs beyond its handler; other-core interrupts cost at most 2.2%

Slowdown is the disturbed p50 (or p99.9) over the isolation p50 (or p99.9) of the same configuration. Medians across configurations, range in brackets ([disturbance table](../experiments/esp32-mlp-2026-12-13/index.md#disturbance-inflation)):

| Interrupt | Weights | p50 slowdown | p99.9 slowdown | Overhead per interrupt beyond body |
|---|---|---:|---:|---:|
| other core, 10 kHz × 5 µs | RAM or flash ≤ 32 KiB | 1.005× (1.002–1.022) | 1.005× | — |
| other core, 10 kHz × 5 µs | flash > 32 KiB | 1.001× (1.000–1.004) | 1.001× (n < 1,000) | — |
| same core, 10 kHz × 5 µs | RAM or flash ≤ 32 KiB | 1.097× (1.094–1.116) | 1.099× | 3.8 µs (3.6–3.9) |
| same core, 10 kHz × 5 µs | flash > 32 KiB | 1.078× (1.061–1.084) | 1.078× (n < 1,000) | 2.2 µs (0.7–2.8) |
| same core, 50 kHz × 1 µs | RAM or flash ≤ 32 KiB | 1.312× (1.299–1.327) | 1.311× | 3.7 µs (3.6–3.9) |
| same core, 50 kHz × 1 µs | flash > 32 KiB | 1.196× (1.177–1.214) | 1.197× (n < 1,000) | 2.3 µs (2.0–2.5) |

The RAM or ≤ 32 KiB p99.9 medians use the 28 configurations per row with n = 2,000–10,000 and leave out int8 2×256 in RAM (n = 719). All flash > 32 KiB configurations have n = 72–266, where p99.9 is close to the maximum, so those p99.9 slowdowns approximate max-to-max ratios.

The per-interrupt overhead is (disturbed timed span − passes × isolation mean) / ISR fires − body, from the `runs` entries in `meta.json`; the RAM or ≤ 32 KiB figure matches the report's note of about 4 µs. For those configurations the same-core slowdown is close to 1 / (1 − rate × (body + 3.8 µs)): 1.096× at 10 kHz × 5 µs and 1.316× at 50 kHz × 1 µs. Both disturbances have a 5% handler duty, but 50 kHz × 1 µs costs 3.2 times as much because it pays the fixed overhead five times as often.

The interrupt shifts the whole distribution. Across the 84 disturbed configurations with n ≥ 1,000, p99.9 slowdown and p50 slowdown differ by at most 0.022 (median 0.0019). The other 48 have n = 72–719, too few for a p99.9.

## Safe loop rates at 50% headroom range from 3,243 Hz to 12 Hz

Maximum loop rate = 0.5 / isolation p99.9, in Hz ([isolation table](../experiments/esp32-mlp-2026-12-13/index.md#isolation-time-per-pass), `max safe rate Hz`). Rows marked n < 1,000 use the maximum pass time instead of p99.9, as the report does: float32 2×128 and 2×256 from flash (n = 72–266) and int8 2×256 from flash and RAM (n = 208–719). Under same-core interrupts, divide by the slowdown above.

| Network | Kernel | Placement | ReLU | GELU | sigmoid | tanh |
|---|---|---|---:|---:|---:|---:|
| 2×64 | float32 | RAM | 3,243 | 1,917 | 1,570 | 1,439 |
| 2×64 | float32 | flash | 2,941 | 1,601 | 1,260 | 1,259 |
| 2×64 | int8 | RAM | 1,129 | 1,130 | 1,130 | 1,130 |
| 2×64 | int8 | flash | 1,129 | 1,130 | 1,130 | 1,122 |
| 2×128 | float32 | RAM | 1,053 | 733 | 621 | 582 |
| 2×128 | float32 | flash, n < 1,000 | 44 | 42 | 42 | 41 |
| 2×128 | int8 | RAM | 392 | 392 | 392 | 392 |
| 2×128 | int8 | flash | 387 | 362 | 387 | 362 |
| 2×256 | float32 | RAM | does not fit | does not fit | does not fit | does not fit |
| 2×256 | float32 | flash, n < 1,000 | 13 | 12 | 12 | 12 |
| 2×256 | int8 | RAM, n < 1,000 | 120 | 120 | 120 | 120 |
| 2×256 | int8 | flash, n < 1,000 | 35 | 35 | 35 | 35 |
