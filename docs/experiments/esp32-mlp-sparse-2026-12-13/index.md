---
title: "ESP32 MLP forward-pass latency, sparse sweep with interrupts"
date: 2026-12-13
started_utc: "2026-12-13T05:12:03.096110+00:00"
board: "esp32"
profile: "sparse"
run_id: "20261213T051203Z"
tags:
  - "esp32"
  - "sparse"
  - "ESP32-D0WD-V3-v3.1"
  - "experiment: mlp-bench"
---

--8<-- "docs/experiments/esp32-mlp-sparse-2026-12-13/report.md"

## Provenance: source and build metadata

- board: esp32
- chip: ESP32-D0WD-V3-v3.1
- cpu: 240 MHz
- compiler: `gcc-14.2.0`
- flags: `-O2,__cplusplus=202002,fast_code=iram,libm=flash,divsf3=flash`
- fixture hash: `0ae44000`
- git commit: ae585aaa6847bcd91865f9c67c497acea0baf277
- run id: 20261213T051203Z
- profile: sparse
- only isolation: False
- sample counts: 1,216,000 samples over 176 runs
- reproduce: `uv run mlpbench sweep --board esp32 --sparse`
- original path: `results/esp32/20261213T051203Z`

## Raw data files

- [latency_model.json](latency_model.json)
- [meta.json](meta.json)
- [samples.csv.gz](samples.csv.gz)
