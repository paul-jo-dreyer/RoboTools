---
title: "ESP32 MLP forward-pass latency, isolation and 3 interrupt settings"
date: 2026-12-13
started_utc: "2026-12-13T08:59:02.963725+00:00"
board: "esp32"
run_id: "20261213T085902Z"
tags:
  - "esp32"
  - "ESP32-D0WD-V3-v3.1"
  - "experiment: mlp-bench"
---

--8<-- "docs/experiments/esp32-mlp-2026-12-13/report.md"

## Provenance: source and build metadata

- board: esp32
- chip: ESP32-D0WD-V3-v3.1
- cpu: 240 MHz
- compiler: `gcc-14.2.0`
- flags: `-O2,__cplusplus=202002,fast_code=iram,libm=flash,divsf3=flash`
- fixture hash: `0ae44000`
- git commit: 63ee2fbe306ceb9e1a2979d3467003fbeb94971f (dirty)
- run id: 20261213T085902Z
- only isolation: False
- sample counts: 628,096 samples over 176 runs
- reproduce: `uv run mlpbench sweep --board esp32`
- original path: `.claude/worktrees/mlp-bench/results/esp32/20261213T085902Z`

## Raw data files

- [latency_model.json](latency_model.json)
- [meta.json](meta.json)
- [samples.csv.gz](samples.csv.gz)
