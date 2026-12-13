# mlpbench: MLP forward-pass latency on microcontrollers

Design: `docs/superpowers/specs/2026-12-12-mlp-embedded-benchmark-design.md`. Settings: `tools/bench/bench.toml`.

## Regenerate weights and fixtures after changing `[network]` or `[quant]`

```
uv run mlpbench gen          # writes test_data/mlp/generated/*.hpp
```

The firmware's HELLO reports a fixture hash; `sweep` refuses a board whose hash differs from the host's.

## Run a sweep: `--flash` uploads first, profiles shorten it

```
uv run mlpbench sweep --board esp32    --port /dev/ttyUSB0 --flash --sparse
uv run mlpbench sweep --board teensy41 --port /dev/ttyACM0 --flash
```

| Flag | Effect | ESP32 time |
|---|---|---|
| `--quick` | smoke test | ~1 min |
| `--sparse` | subset in `[profiles.sparse]` | ~43 min |
| `--sparse --only-isolation` | no disturbance interrupts | ~10 min |
| none | full matrix | ~5.5 h |

Output goes to `results/<board>/<run-id>/` (gitignored): `samples.csv`, `meta.json`. An interrupted sweep continues with `--resume results/<board>/<run-id>`.

## Report, plots and the sim latency model

```
uv run mlpbench report results/esp32/<id> [results/teensy41/<id>]
```

Writes `report.md`, `plots/` and `latency_model.json` into each run folder; with two folders it also writes a board comparison to `results/comparison/`. Load the model in a sim with `robotools.latency_model.LatencyModel.load(path).sampler(...)`.

## Keep a run in git with `./site.sh keep`

Runs stay untracked unless kept: `./site.sh keep results/<board>/<id> --slug <slug>` copies the run (raw CSV gzipped) into `docs/experiments/<slug>/` with a page. See `docs/index.md`.

## Add a board: one PlatformIO env, one port file, one `bench.toml` entry

1. `firmware/mlp_bench/platformio.ini`: add `[env:<name>]`.
2. `firmware/mlp_bench/src/ports/<name>.{hpp,cpp}`: implement `port.hpp` (cycle counter, regions, disturbance timer, serial, task start).
3. `tools/bench/bench.toml`: add `[boards.<name>]` with `env`, kernels, placements and cores.

No other file should need to change; if one does, fix the port abstraction instead.
