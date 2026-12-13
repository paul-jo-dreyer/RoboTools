# MLP Embedded Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure per-pass latency distributions of float32 and int8 MLP forward passes on an ESP32 and a Teensy 4.1, in isolation and under an interrupt sweep. Produce raw CSV, a report, and a latency-model JSON for the simulator.

**Architecture:**
- **Python host tooling** (`tools/bench/mlpbench`) owns the configuration, weight generation, quantization and the bit-exact reference. It emits C headers into `test_data/mlp/generated/`.
- **Header-only C++ kernels** (`cpp/include/robotools/nn/`) are tested on the host against those headers.
- **One PlatformIO firmware per board** (`firmware/mlp_bench/`) holds every configuration. The host drives it over a line-based serial protocol, then writes the three outputs. The sim-side sampler lives in `python/robotools/latency_model.py`.

**Tech Stack:** C++17, CMake ≥ 3.24 + Catch2 v3 (FetchContent), PlatformIO (Arduino framework; `espressif32`, `teensy`), CMSIS-NN (Teensy only), Python 3.14 via uv (numpy, pandas, matplotlib, pyserial, pytest; `tomllib` from the stdlib for the config file).

**Spec:** `docs/superpowers/specs/2026-12-12-mlp-embedded-benchmark-design.md`. Read it before any task.

## Global Constraints

- Network: `in(32) -> Dense(H) -> act -> Dense(H) -> act -> Dense(8)` with a linear output. H ∈ {64, 128, 256}. In and out sizes come from the config file, never hard-coded in C++. Firmware reads `MLPB_IN` and `MLPB_OUT` from the generated header.
- Activation names: `relu`, `gelu`, `sigmoid`, `tanh`. GELU is the exact `0.5·x·(1+erf(x/√2))`.
- Kernel names: `f32-portable`, `i8-portable`, `i8-cmsisnn` (Teensy only).
- Placement names: ESP32 `ram`, `flash`. Teensy `dtcm`, `ocram`, `flash`.
- Disturbance: `none`, or rate_hz ∈ {1000, 10000, 50000} × body_us ∈ {1, 5, 20} × core ∈ {`same`, `other`}. `other` exists on the ESP32 only. Skip any combination with rate × body > 0.5 duty.
- Measurement defaults: warmup 50, batch 1000, samples 10000, input set of 256 vectors used in order `i mod 256`.
- Every int8 pass is timed float in → float out: `t0` quantize `t1` kernel `t2` dequantize `t3`. Store `e2e = t3−t0` and `kern = t2−t1`. For f32, `kern = e2e`. Headline numbers, speedups and the latency model use **e2e**.
- Kernels must not allocate on the heap or throw exceptions. On the ESP32 they must use only float libm calls (`expf`, `tanhf`, `erff`), never `double`.
- Fixed clocks: ESP32 at 240 MHz with Wi-Fi and BT off and the benchmark pinned to core 1. Teensy at 600 MHz stock. `-O2` on both.
- int8 math follows TFLite-Micro and CMSIS-NN conventions:
  - Weights are symmetric: zero point 0, per output channel when `[quant] per_channel = true`.
  - Activations are asymmetric int8. Accumulators and biases are int32.
  - Requantization is `MultiplyByQuantizedMultiplier`: a saturating rounding doubling high-mul followed by a rounding right shift, the same as CMSIS-NN's default `arm_nn_requantize` built **without** `CMSIS_NN_USE_SINGLE_ROUNDING`.
- Input quantization: `q = clamp(round_half_away(x * inv_scale) + zp, -128, 127)`, computed in float32 on both host and device.
- Output dequantization: `y = float(q − zp) * scale`.
- A placement that doesn't fit is reported as "does not fit" (`NOFIT`), never silently skipped.
- Weights use PyTorch's default `nn.Linear` init: W and b ~ U(−1/√fan_in, 1/√fan_in). The seed comes from the config file.

## Wire Protocol (contract between Tasks 8, 9, 10 and 11)

ASCII lines terminated by `\n`. Host → device commands. Device → host replies. Every reply ends with `OK` or `ERR <msg>`.

```
HELLO
  -> INFO board=<esp32|teensy41> chip=<str> cpu_hz=<u32> overhead_cycles=<u32> fixture_hash=<hex8> compiler=<str> flags=<str>
  -> OK
CHECK <hidden> <kernel> <activation>
  -> Y <input_idx> <out0> ... <out{OUT-1}>      # %.9g floats, one line per test input (first 16 inputs)
  -> OK
RUN <hidden> <kernel> <activation> <placement> <rate_hz> <body_us> <core> <samples> <batch> <warmup>
  -> NOFIT <bytes_needed> <capacity>  then OK     # placement doesn't fit
  -> UNSUPPORTED <reason>             then OK     # e.g. kernel/core not on this board
  or
  -> B <batch_idx>
  -> S <e2e_cycles> <kern_cycles>                # `batch` lines per batch, pass order
  ... (repeat B/S blocks)
  -> DONE fires=<u32> duration_cycles=<u64>
  -> OK
```

`rate_hz=0 body_us=0 core=same` means no disturbance. `fixture_hash` is the hash the generator writes into the header. The host refuses to sweep if it doesn't match the local fixtures, because that means the firmware is stale.

## Review Focus

1. **Lost or garbled serial lines** at 921600 baud on the CP2102. The host must reject any RUN whose S-line count ≠ samples or that is missing DONE, and retry it once. It must never write partial data. Pinned in Task 11 (`test_parse_run_rejects_short_batch`).
2. **The ESP32 resets when the port opens** (DTR/RTS toggling), or the device resets mid-sweep. The host waits for a successful HELLO with a timeout after opening. A sweep re-run resumes and skips configs already present in `samples.csv`. Pinned in Task 11 (`test_sweep_resume_skips_completed`).
3. **Stale firmware vs. fixtures.** The headers were regenerated but the board wasn't reflashed. The host compares `fixture_hash` and aborts with a clear message. Pinned in Task 11 (`test_hash_mismatch_aborts`).
4. **The interrupt rate isn't achieved**, for example ISR overhead at 50 kHz. The host flags a run when `fires` deviates more than 5% from `rate_hz × duration`. The report marks flagged runs and the model keeps them but tags them `"flagged": true`. Pinned in Task 12 (`test_flag_isr_rate_mismatch`).
5. **NOFIT and UNSUPPORTED results** have to flow through every output: a NOFIT row in the metadata, "does not fit" in the report table, and no entry in the model. Pinned in Task 12 (`test_report_lists_nofit`) and Task 13 (`test_model_excludes_nofit`).

---

### Task 1: Repo scaffolding (Python project, CMake, ignores)

**Files:**
- Move: `RoboTools/pyproject.toml` → `pyproject.toml`, `RoboTools/.python-version` → `.python-version`. Delete `RoboTools/main.py` and `RoboTools/README.md` (the uv template), then the empty `RoboTools/` dir. These files are untracked; confirm with `cat` that they are still the template before deleting.
- Modify: `pyproject.toml`
- Create: `.gitignore`, `CMakeLists.txt`, `CMakePresets.json`, `cpp/tests/CMakeLists.txt`, `cpp/tests/test_smoke.cpp`, `python/robotools/__init__.py`, `tools/bench/mlpbench/__init__.py`, `tools/bench/tests/test_smoke.py`

**Interfaces:**
- Produces: `uv run pytest` runs `tools/bench/tests` and `python/tests`. `cmake --preset dev && cmake --build --preset dev && ctest --preset dev` builds and runs C++ tests. Interface target `robotools_nn` (include dir `cpp/include`). Option `ROBOTOOLS_BUILD_TESTS` (default OFF; the `dev` preset turns it ON).

- [ ] **Step 1:** Write `pyproject.toml`:
  - Build backend: hatchling.
  - Wheel packages: `python/robotools` and `tools/bench/mlpbench`.
  - `requires-python = ">=3.14"`.
  - Deps: `numpy`, `pandas`, `matplotlib`, `pyserial`. Dev group: `pytest`.
  - `[tool.pytest.ini_options] testpaths = ["tools/bench/tests", "python/tests"]`.
  - Script `mlpbench = "mlpbench.cli:main"`.
- [ ] **Step 2:** Write `.gitignore`: `build/`, `.venv/`, `__pycache__/`, `.pio/`, `results/`.
- [ ] **Step 3:** Write `CMakeLists.txt` (C++17, `robotools_nn` INTERFACE lib, `add_subdirectory(cpp/tests)` under the option). Write `cpp/tests/CMakeLists.txt` (FetchContent Catch2 v3.7.x, `catch_discover_tests`). Write a `dev` preset with binaryDir `build/dev`, Debug, tests ON, and a matching test preset.
- [ ] **Step 4:** Smoke tests: `test_smoke.cpp` with `TEST_CASE("smoke") { REQUIRE(1 + 1 == 2); }`, and `test_smoke.py` with `def test_import(): import mlpbench, robotools`.
- [ ] **Step 5:** Run `uv sync && uv run pytest -q`. Expected: `1 passed`. Run `cmake --preset dev && cmake --build --preset dev && ctest --preset dev`. Expected: `100% tests passed`.
- [ ] **Step 6:** Commit: `git add pyproject.toml .python-version .gitignore CMakeLists.txt CMakePresets.json cpp python tools uv.lock && git commit -m "build: scaffold python project and host C++ test build"`

---

### Task 2: Config, weight generation, float reference

**Files:**
- Create: `tools/bench/bench.toml`, `tools/bench/mlpbench/config.py`, `tools/bench/mlpbench/netgen.py`, `tools/bench/mlpbench/reference.py`
- Test: `tools/bench/tests/test_config.py`, `tools/bench/tests/test_netgen.py`

**Interfaces:**
- Produces:
  - `load_config(path: Path) -> BenchConfig`. A frozen dataclass with fields `n_in:int, n_out:int, hidden:list[int], activations:list[str], seed:int, n_inputs:int, n_check:int, warmup:int, batch:int, samples:int, rates_hz:list[int], body_us:list[int], max_duty:float, per_channel:bool, headroom:float, boards:dict[str, BoardConfig]`.
  - `BoardConfig(name, env, baud, kernels:list[str], placements:list[str], cores:list[str])`.
  - `RunConfig(board, hidden, kernel, activation, placement, rate_hz, body_us, core)`: a frozen dataclass with `.key() -> tuple`.
  - `expand_matrix(cfg, board: str) -> list[RunConfig]`
  - `FloatNet(hidden:int, weights:list[np.ndarray[float32]] (shapes (H,in),(H,H),(out,H)), biases:list[np.ndarray[float32]])`
  - `make_net(cfg, hidden:int) -> FloatNet`
  - `make_inputs(cfg) -> np.ndarray[float32] (n_inputs, n_in)`
  - `forward_f32(net, activation:str, x: np.ndarray) -> np.ndarray[float32]` (batched)
  - `ACTIVATIONS: dict[str, Callable[[np.ndarray], np.ndarray]]` (float64 in, float64 out)

- [ ] **Step 1:** Write `bench.toml` with the Global Constraints values:
  - `[network] in=32 out=8 hidden=[64,128,256] activations=["relu","gelu","sigmoid","tanh"] seed=1234`
  - `[measure] warmup=50 batch=1000 samples=10000 n_inputs=256 n_check=16`
  - `[disturbance] rates_hz=[1000,10000,50000] body_us=[1,5,20] max_duty=0.5`
  - `[quant] per_channel=true`
  - `[report] headroom=0.5`
  - `[boards.esp32] env="esp32dev" baud=921600 kernels=["f32-portable","i8-portable"] placements=["ram","flash"] cores=["same","other"]`
  - `[boards.teensy41] env="teensy41" baud=921600 kernels=["f32-portable","i8-portable","i8-cmsisnn"] placements=["dtcm","ocram","flash"] cores=["same"]`
- [ ] **Step 2:** Write the failing tests:
  - `test_expand_matrix_counts`: the esp32 matrix has 3·4·2·2·(1 + 8·2) = 816 entries; the teensy41 matrix has 3·4·3·3·(1 + 8) = 324.
  - `test_duty_rule_skips_50k_20us`: no RunConfig has `(rate_hz, body_us) == (50000, 20)`; `(50000, 5)` is present.
  - `test_none_disturbance_encoding`: the isolation runs have `rate_hz == 0, body_us == 0, core == "same"`.
  - `test_init_bounds`: for H=128, `abs(W1).max() <= 1/sqrt(128)` and `W0` bound is `1/sqrt(32)`.
  - `test_make_net_deterministic`: two calls give identical arrays; a different seed gives different arrays.
  - `test_activation_values`: `gelu(1.0) ≈ 0.8413447461`, `sigmoid(0) == 0.5`, `tanh(1) ≈ 0.7615941560`, `relu(-1) == 0` (abs tol 1e-9).
  - `test_forward_shape`: `forward_f32(net, "gelu", inputs).shape == (256, 8)`, dtype float32.
- [ ] **Step 3:** Run `uv run pytest tools/bench/tests -q`. Expected: FAIL (ImportError).
- [ ] **Step 4:** Implement `config.py`, `netgen.py` (use `np.random.default_rng(seed + hidden)`; inputs `rng.standard_normal` with seed `seed`), and `reference.py`. Compute GELU with `math.erf` vectorized in float64, then cast the layer output to float32 after each layer.
- [ ] **Step 5:** Run the tests. Expected: all PASS.
- [ ] **Step 6:** Commit: `feat(bench): config, weight generation and float reference`.

---

### Task 3: Quantization and bit-exact int8 reference

**Files:**
- Create: `tools/bench/mlpbench/quantize.py`
- Test: `tools/bench/tests/test_quantize.py`

**Interfaces:**
- Consumes: `FloatNet`, `forward_f32`, `ACTIVATIONS`, `make_inputs` (Task 2).
- Produces:
  - `quantize_multiplier(real: float) -> tuple[int, int]`, returning `(mult_q31, shift)` with TFLite semantics: shift > 0 means left shift.
  - `requantize(acc: np.ndarray[int64], mult, shift) -> np.ndarray[int64]`, which is `MultiplyByQuantizedMultiplier`, vectorized, with per-channel `mult` and `shift` arrays allowed.
  - `QuantLayer(w:int8 (out,in), bias:int32 (out,), mult:int32 (out,), shift:int32 (out,), in_zp:int, out_zp:int, act_min:int, act_max:int, lut: np.ndarray[int8] (256,) | None, lut_out_scale: float, lut_out_zp: int)`
  - `QuantNet(hidden, layers:list[QuantLayer], in_scale:float, in_zp:int, out_scale:float, out_zp:int)`
  - `quantize_net(net, activation, calib: np.ndarray, per_channel: bool) -> QuantNet`
  - `quantize_input(qnet, x) -> int8 array` and `dequantize_output(qnet, q) -> float32 array`, per the Global Constraints formulas.
  - `forward_i8(qnet, x_float) -> tuple[np.ndarray[float32], np.ndarray[int8]]`
  - `error_stats(y_i8, y_f32) -> dict(max_abs=float, rel_rms=float)`

Layer semantics. The C++ kernel copies these exactly:

```
acc[o]  = bias[o] + Σ_i w[o,i] * (x[i] - in_zp)              # int32
pre[o]  = requantize(acc[o], mult[o], shift[o]) + out_zp      # dense output quantized
pre[o]  = clamp(pre[o], act_min, act_max)                     # relu: act_min = out_zp
out[o]  = lut[pre[o] + 128] if lut is not None else pre[o]    # sigmoid/tanh/gelu via LUT
```

The next layer's `in_zp` is the previous LUT's output zp, or `out_zp` for relu. The final layer has no LUT and full range [-128, 127]. Calibrate each layer's pre-activation range and each LUT's output range on `calib`, using a min/max that always includes 0. The LUT entry for code `c` is `round_half_away(act(dequant(c)) / lut_out_scale) + lut_out_zp`, clamped.

- [ ] **Step 1:** Write the failing tests:
  - `test_quantize_multiplier_roundtrip`: for reals in {0.0003, 0.02, 0.5, 0.99}, `mult * 2**(shift-31)` matches the real value to relative 1e-6.
  - `test_requantize_matches_known_vectors`: hand-computed cases:
    - `requantize(1000, quantize_multiplier(0.25)) == 250`
    - `requantize(-3, mult(0.5)) == -2` (round half away from zero)
    - `requantize(2**31-1, mult(1.0))` saturates to `2**31-1`
  - `test_input_quantize_rounding`: with scale chosen so that `x*inv_scale == 2.5` exactly, `q == 3 + zp`, and `-2.5` gives `-3 + zp`.
  - `test_relu_uses_clamp_not_lut`: for relu, both hidden layers have `lut is None` and `act_min == out_zp`.
  - `test_i8_accuracy`: for every (H, activation), `rel_rms < 0.05` against `forward_f32` on the 256 inputs. If this fails, investigate the calibration before loosening the threshold.
  - `test_forward_i8_deterministic`: two runs give identical int8 outputs.
- [ ] **Step 2:** Run `uv run pytest tools/bench/tests/test_quantize.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement `quantize.py`. Use int64 numpy for the integer math. `per_channel=False` makes `mult` and `shift` constant across `o`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(bench): int8 quantization and bit-exact reference`.

---

### Task 4: Header and fixture emission (`mlpbench gen`)

**Files:**
- Create: `tools/bench/mlpbench/emit.py`, `tools/bench/mlpbench/cli.py`
- Generated (committed): `test_data/mlp/generated/mlpb_fixtures.hpp`, `test_data/mlp/generated/mlpb_net_<H>.hpp` for each H
- Test: `tools/bench/tests/test_emit.py`

**Interfaces:**
- Consumes: Tasks 2–3.
- Produces:
  - `emit_all(cfg, out_dir: Path) -> str`, which writes headers and returns `fixture_hash`: the first 8 hex digits of the sha256 over all emitted header bytes, excluding the hash line itself.
  - CLI `uv run mlpbench gen`, which writes to `test_data/mlp/generated/`.
  - **Header contents (C++ consumers rely on these names):**
    - `mlpb_fixtures.hpp`:
      - `#define MLPB_IN 32`, `MLPB_OUT 8`, `MLPB_N_INPUTS 256`, `MLPB_N_CHECK 16`, `MLPB_FIXTURE_HASH "xxxxxxxx"`
      - `MLPB_FLASH const float mlpb_inputs[256][32]`
      - `#ifndef MLPB_FLASH #define MLPB_FLASH #endif`
    - `mlpb_net_<H>.hpp`, all inside `namespace mlpb::h<H>`:
      - float blob `alignas(16) MLPB_FLASH const float f32_blob[]` plus `constexpr size_t f32_off_w0, f32_off_b0, f32_off_w1, f32_off_b1, f32_off_w2, f32_off_b2, f32_blob_len`. Row-major `W[out][in]`.
      - For each activation `<act>`, an int8 blob `alignas(16) MLPB_FLASH const uint8_t i8_blob_<act>[]` with byte offsets `i8_<act>_off_w0` …, holding int8 weights, int32 bias, mult and shift, and int8[256] LUTs. Use separate blobs per activation, because calibration (and so the quant params) depends on the activation.
      - `constexpr int32_t i8_<act>_in_zp[3], out_zp[3], act_min[3], act_max[3]`, `constexpr bool i8_<act>_has_lut`, `constexpr float i8_<act>_in_scale, in_zp_input, out_scale, out_zp_final`.
      - Expected outputs: `expected_f32_<act>[16][8]` (from `forward_f32`) and `expected_i8_<act>[16][8]` (int8 from `forward_i8`), for the first 16 inputs.

- [ ] **Step 1:** Write the failing tests:
  - `test_emit_deterministic`: emitting twice into tmp dirs gives byte-identical files and the same hash.
  - `test_emit_symbols_present`: `mlpb_net_128.hpp` contains `namespace mlpb::h128`, `f32_blob_len`, `i8_blob_gelu`, `expected_i8_tanh`.
  - `test_blob_offsets_consistent`: parse `f32_blob_len` from the text; it equals `32*128 + 128 + 128*128 + 128 + 128*8 + 8`.
  - `test_float_literals_roundtrip`: emitted float literals use `%.9g` with an `f` suffix, so parsing them back gives the exact float32 values.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement `emit.py` and the `cli.py` `gen` subcommand (argparse with subcommands `gen`, `sweep`, `report`; Tasks 11–13 add the latter two).
- [ ] **Step 4:** Run the tests. Expected: PASS. Run `uv run mlpbench gen`. Expected: it prints the hash and writes 4 headers.
- [ ] **Step 5:** Commit, including the generated headers: `feat(bench): emit weight/fixture headers`.

---

### Task 5: f32 portable kernel (host-tested)

**Files:**
- Create: `cpp/include/robotools/nn/activation.hpp`, `cpp/include/robotools/nn/mlp_f32.hpp`
- Test: `cpp/tests/test_mlp_f32.cpp` (add to `cpp/tests/CMakeLists.txt` with include dir `test_data/mlp/generated`)

**Interfaces:**
- Consumes: generated headers (Task 4).
- Produces (namespace `robotools::nn`):
  - `enum class Act : uint8_t { ReLU, GELU, Sigmoid, Tanh };`
  - `template <Act A> inline float activate(float x);`
  - `template <int In, int H, int Out> struct MlpF32 { const float *w0, *b0, *w1, *b1, *w2, *b2; };`
  - `template <int In, int H, int Out> MlpF32<In,H,Out> mlp_f32_from_blob(const float* blob, size_t off_w0, size_t off_b0, size_t off_w1, size_t off_b1, size_t off_w2, size_t off_b2);`
  - `template <int In, int H, int Out, Act A> void forward_f32(const MlpF32<In,H,Out>& m, const float* x, float* y);` Scratch is two `float[H]` on the stack. The activation is a template parameter, so there are no branches in the inner loops.

- [ ] **Step 1:** Write the failing test `forward_f32 matches host reference`. For each H ∈ {64, 128, 256} and each act, run the 16 check inputs and require each output to be within `1e-5 * max(1, |expected|)` of `expected_f32_<act>`. Use a macro or a template helper over the generated namespaces.
- [ ] **Step 2:** Run `cmake --build --preset dev && ctest --preset dev -R f32`. Expected: compile failure (missing header).
- [ ] **Step 3:** Implement the two headers. Use only `expf`, `tanhf`, `erff` and float literals (`0.5f`, `0.70710678f`).
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(nn): header-only f32 MLP kernel`.

---

### Task 6: i8 portable kernel (host-tested, bit-exact)

**Files:**
- Create: `cpp/include/robotools/nn/quant.hpp`, `cpp/include/robotools/nn/mlp_i8.hpp`
- Test: `cpp/tests/test_mlp_i8.cpp`

**Interfaces:**
- Consumes: `Act` (Task 5), generated headers (Task 4).
- Produces (namespace `robotools::nn`):
  - `int32_t requantize(int32_t acc, int32_t mult, int32_t shift);` This is the same math as Task 3 `requantize`.
  - `int8_t quantize_input(float x, float inv_scale, int32_t zp);` and `float dequantize_output(int8_t q, float scale, int32_t zp);`
  - `struct QLayerI8 { const int8_t* w; const int32_t* bias; const int32_t* mult; const int32_t* shift; int32_t in_zp, out_zp, act_min, act_max; const int8_t* lut; };` (`lut == nullptr` means no LUT)
  - `template <int In, int H, int Out> struct MlpI8 { QLayerI8 l0, l1, l2; float in_inv_scale; int32_t in_zp; float out_scale; int32_t out_zp; };`
  - `template <int In,int H,int Out> MlpI8<In,H,Out> mlp_i8_from_blob(...)`. Its parameters mirror the emitted offsets and constants for one activation.
  - `template <int In,int H,int Out> void forward_i8_kernel(const MlpI8<In,H,Out>&, const int8_t* xq, int8_t* yq);`
  - `template <int In,int H,int Out> void quantize_vec(const MlpI8<In,H,Out>&, const float* x, int8_t* xq);` and `dequantize_vec(..., const int8_t* yq, float* y)`.

- [ ] **Step 1:** Write the failing tests:
  - `requantize known vectors`: the same cases as Task 3's `test_requantize_matches_known_vectors`.
  - `forward_i8 bit-exact`: for all H and acts, `quantize_vec` → `forward_i8_kernel` gives `yq` equal to `expected_i8_<act>` exactly, for all 16 inputs.
  - `cycle delta survives wrap`: `uint32_t a = 0xFFFFFF00u, b = 0x00000100u; REQUIRE(b - a == 0x200u)`. This documents that the firmware's unsigned subtraction is wrap-safe.
- [ ] **Step 2:** Run `ctest --preset dev -R i8`. Expected: FAIL.
- [ ] **Step 3:** Implement. `requantize` follows TFLite `MultiplyByQuantizedMultiplier`: a saturating rounding doubling high-mul (nudge ±(1<<30)), then a rounding divide by a power of two (round half away from zero).
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(nn): header-only int8 MLP kernel, bit-exact with reference`.

---

### Task 7: CMSIS-NN backend (host-tested where possible)

**Files:**
- Create: `cpp/include/robotools/nn/mlp_i8_cmsisnn.hpp`
- Test: `cpp/tests/test_mlp_i8_cmsisnn.cpp`
- Modify: `cpp/tests/CMakeLists.txt` (FetchContent CMSIS-NN at a pinned tag, test target only)

**Interfaces:**
- Consumes: `MlpI8`, `QLayerI8` (Task 6).
- Produces: `template <int In,int H,int Out> void forward_i8_cmsisnn(const MlpI8<In,H,Out>&, const int8_t* xq, int8_t* yq, int32_t* ctx_buf);`, compiled only when `MLPB_HAVE_CMSISNN` is defined. Dense layers go through CMSIS-NN; clamping and LUTs reuse the Task 6 code. `constexpr size_t cmsisnn_ctx_bytes<In,H,Out>()` gives the scratch size. The caller owns the buffer, so there is no heap.

- [ ] **Step 1:** Pin a CMSIS-NN release tag (the latest at execution time). Check which fully-connected API it exposes: `arm_fully_connected_per_channel_s8`, or only per-tensor `arm_fully_connected_s8`. Check whether it needs precomputed kernel sums (`arm_vector_sum_s8`). Record the tag and the findings in a comment at the top of the header. **If per-channel FC is absent, set `[quant] per_channel = false` in `bench.toml`, rerun `mlpbench gen`, and commit the regenerated headers.**
- [ ] **Step 2:** Write the failing test `cmsisnn bit-exact with portable`: for all H and acts, the outputs equal `expected_i8_<act>` exactly. Mark it `[cmsisnn]` and build it only if the CMSIS-NN host build succeeds. If CMSIS-NN won't build for x86 with its generic C paths, document that in the header comment and skip the test. Bit-exactness is then checked on the device by `CHECK` in Task 10.
- [ ] **Step 3:** Run `ctest --preset dev -R cmsisnn`. Expected: FAIL.
- [ ] **Step 4:** Implement. CMSIS-NN offsets: `input_offset = -in_zp`, `filter_offset = 0`, `output_offset = out_zp`, `activation = {act_min, act_max}`. The host build must **not** define `CMSIS_NN_USE_SINGLE_ROUNDING`.
- [ ] **Step 5:** Run the tests. Expected: PASS, or skipped with the documented reason.
- [ ] **Step 6:** Commit: `feat(nn): CMSIS-NN int8 backend`.

---

### Task 8: Firmware skeleton, port interface, ESP32 port, HELLO/CHECK

**Files:**
- Create:
  - `firmware/mlp_bench/platformio.ini`
  - `firmware/mlp_bench/src/main.cpp`
  - `firmware/mlp_bench/src/port.hpp`
  - `firmware/mlp_bench/src/ports/esp32.hpp`, `firmware/mlp_bench/src/ports/esp32.cpp`
  - `firmware/mlp_bench/src/registry.hpp`, `firmware/mlp_bench/src/registry.cpp`
  - `firmware/mlp_bench/src/protocol.hpp`, `firmware/mlp_bench/src/protocol.cpp`

**Interfaces:**
- Consumes: kernels (Tasks 5–7), generated headers.
- Produces:
  - `port.hpp` includes the board header chosen by `#if defined(ARDUINO_TEENSY41)` / `defined(ESP32)`:

    ```cpp
    namespace port {
    enum class Region : uint8_t { Flash, Ram, Dtcm, Ocram };
    enum class Core   : uint8_t { Same, Other };
    void        init();                         // clocks, radios off, pin to bench core, watchdog
    inline uint32_t cycles();                   // defined in board header, always inline
    uint32_t    cpu_hz();
    const char* board_name();                   // "esp32" | "teensy41"
    const char* chip_info();
    bool        region_supported(Region r);
    uint8_t*    region_buffer(Region r, size_t* capacity);   // nullptr for Flash
    bool        disturbance_start(uint32_t rate_hz, uint32_t body_cycles, Core core);
    void        disturbance_stop();
    uint32_t    disturbance_fires();
    }
    ```

  - The board header defines `MLPB_FLASH`, empty on the ESP32 since `const` is already in flash. It is included before the generated headers.
  - `registry.hpp`: `struct NetEntry { uint16_t hidden; uint8_t kernel; uint8_t act; size_t blob_bytes; const void* flash_blob; BatchFn run_batch; CheckFn check; };` where `using BatchFn = void(*)(const void* blob, const float* inputs, uint32_t start_idx, uint16_t n, uint32_t* e2e, uint32_t* kern);` and `using CheckFn = void(*)(const void* blob, float* out /* [16][OUT] */);`. Also `const NetEntry* find_net(uint16_t hidden, uint8_t kernel, uint8_t act);`. Each `run_batch` is a template instantiation, with the kernel and activation as template parameters, so there are no indirect calls inside the timed loop.
  - `protocol.cpp`: line reader and parser for the Wire Protocol, plus `cmd_hello`, `cmd_check`, and a `cmd_run` stub that replies `ERR not implemented`.

- [ ] **Step 1:** `platformio.ini`:
  - `[env]` common: `framework = arduino`, `build_unflags = -Os`, `build_flags = -O2 -std=gnu++17 -I../../cpp/include -I../../test_data/mlp/generated -Isrc`, `monitor_speed = 921600`.
  - `[env:esp32dev]`: `platform = espressif32`, `board = esp32dev`, `board_build.f_cpu = 240000000L`, `upload_speed = 921600`.
- [ ] **Step 2:** Implement the ESP32 port:
  - `cycles()` uses `esp_cpu_get_cycle_count()`.
  - `init()` turns radios off, using `WiFi.mode(WIFI_OFF)` and `btStop()` only if those libraries are linked; otherwise it does nothing.
  - The bench loop runs in a FreeRTOS task pinned to core 1 via `xTaskCreatePinnedToCore`. Arduino's `loop()` just deletes itself.
  - Unsubscribe the bench task from the task watchdog during runs.
  - `chip_info()` reports `ESP.getChipModel()` and revision.
- [ ] **Step 3:** Implement `HELLO`. `overhead_cycles` is the median of 1000 empty `t1 = cycles(); t0 = cycles()` deltas, measured at boot.
- [ ] **Step 4:** Implement `CHECK`. For the given net, run the 16 check inputs through the e2e path (f32: forward; i8: quantize → kernel → dequantize) and print `Y` lines with `%.9g`.
- [ ] **Step 5:** Run `cd firmware/mlp_bench && pio run -e esp32dev`. Expected: SUCCESS. Record the flash and RAM usage it prints.
- [ ] **Step 6:** Hardware check:
  - Upload with `pio run -e esp32dev -t upload --upload-port /dev/ttyUSB0`.
  - Send `HELLO` with a short pyserial snippet. Expected: an `INFO board=esp32 … cpu_hz=240000000 … fixture_hash=<same as mlpbench gen>` line, then `OK`.
  - Send `CHECK 128 f32-portable gelu`. Expected: 16 `Y` lines within 1e-5 relative of `expected_f32_gelu`.
  - Send `CHECK 128 i8-portable gelu`. Expected: dequantized values equal to the host's dequantized `expected_i8_gelu`.
- [ ] **Step 7:** Commit: `feat(firmware): ESP32 port, registry, HELLO/CHECK`.

---

### Task 9: RUN on ESP32: batches, placement, disturbance

**Files:**
- Modify: `firmware/mlp_bench/src/protocol.cpp`, `firmware/mlp_bench/src/ports/esp32.cpp`
- Create: `firmware/mlp_bench/src/runner.hpp`, `firmware/mlp_bench/src/runner.cpp`

**Interfaces:**
- Consumes: the port and registry (Task 8).
- Produces: `RunStatus run(const RunRequest& rq, Print& out);`. `RunRequest` mirrors the RUN fields. `RunStatus` is `{Ok, NoFit, Unsupported}`.

Runner algorithm, which mirrors spec §5:
1. Look up the net. If it isn't found, return UNSUPPORTED.
2. Resolve the placement. `flash` uses the flash blob directly. For RAM regions, get `region_buffer`; if `blob_bytes > capacity`, return `NOFIT <bytes> <cap>`; otherwise `memcpy` the blob into the region and use that copy.
3. Copy `mlpb_inputs` into a static RAM array.
4. Start the disturbance (`body_cycles = body_us * cpu_hz / 1e6`). If the port returns false, return UNSUPPORTED.
5. Run `warmup` passes and discard them.
6. Loop: `run_batch(blob, inputs, pass_idx, batch, e2e_buf, kern_buf)`, stop nothing, then print `B` and the `S` lines, until `samples` is reached. The disturbance keeps running while printing.
7. Stop the disturbance and print `DONE fires=… duration_cycles=…`. `duration_cycles` sums only the timed batches, using a 64-bit accumulation of per-batch spans.

ESP32 specifics:
- `region_buffer(Ram)` is a static `uint8_t[96*1024]` aligned to 16 in DRAM. If the link fails, shrink it in 8 KB steps and record the final size in a comment.
- Disturbance uses `gptimer` at 1 MHz resolution with alarm period `1e6 / rate_hz` and auto-reload. The ISR is `IRAM_ATTR`: it busy-waits `body_cycles` on the cycle counter and increments a volatile counter.
- To put the ISR on a given core, create and enable the timer from a short helper task pinned to that core: core 1 for `same`, core 0 for `other`. An interrupt is allocated on the core that registers it.

- [ ] **Step 1:** Implement the runner and the ESP32 region and disturbance code.
- [ ] **Step 2:** Run `pio run -e esp32dev`. Expected: SUCCESS.
- [ ] **Step 3:** Hardware check (upload first):
  - `RUN 64 f32-portable relu ram 0 0 same 2000 1000 50`. Expected: 2 `B` blocks of 1000 `S` lines, then `DONE fires=0`.
  - `RUN 256 f32-portable relu ram 0 0 same 1000 1000 50`. Expected: `NOFIT 305184 <cap>` (exact bytes = `f32_blob_len*4`).
  - `RUN 64 f32-portable relu ram 10000 5 same 2000 1000 50`. Expected: `fires ≈ 10000 * duration_cycles / 240e6` (within 5%), and a median e2e larger than in the isolation run.
  - `… 10000 5 other …`. Expected: a median close to isolation.
- [ ] **Step 4:** Commit: `feat(firmware): RUN with placement and interrupt disturbance on ESP32`.

---

### Task 10: Teensy 4.1 port and CMSIS-NN environment

**Prerequisite:** the Teensy 4.1 is plugged in. Install the platform with `pio pkg install -g -p teensy`.

**Files:**
- Create: `firmware/mlp_bench/src/ports/teensy41.hpp`, `firmware/mlp_bench/src/ports/teensy41.cpp`
- Modify: `firmware/mlp_bench/platformio.ini`, `firmware/mlp_bench/src/registry.cpp` (register `i8-cmsisnn` under `#ifdef MLPB_HAVE_CMSISNN`)

**Interfaces:**
- Consumes: the port interface (Task 8), the runner (Task 9), `forward_i8_cmsisnn` (Task 7).
- Produces: the `teensy41` env. This task is the test that a new board needs only an env and a port file. **No file outside `ports/`, `platformio.ini` and the `#ifdef` registration may change.** If anything else has to change, fix the abstraction in Tasks 8–9 rather than special-casing here.

Teensy specifics:
- `cycles()` is `ARM_DWT_CYCCNT`; enable DWT in `init()`.
- `MLPB_FLASH` is `PROGMEM`. This is required, because plain `const` arrays get copied into RAM at boot on the Teensy 4.
- `region_buffer(Dtcm)` is a static `uint8_t[256*1024]`; `.bss` lands in DTCM by default. `region_buffer(Ocram)` is a `DMAMEM` static `uint8_t[400*1024]`. Shrink either if the link fails, and record the final size.
- Disturbance uses `IntervalTimer`. Its callback busy-waits `body_cycles` and counts fires. `Core::Other` returns false.
- `platformio.ini` `[env:teensy41]`: `platform = teensy`, `board = teensy41`, `board_build.f_cpu = 600000000`. Add `lib_deps` for CMSIS-NN at the tag pinned in Task 7 (git URL), or vendor the needed sources under `firmware/mlp_bench/lib/cmsisnn/` if PlatformIO can't build the repo directly. Add `build_flags = ${env.build_flags} -DMLPB_HAVE_CMSISNN -DARM_MATH_DSP`.

- [ ] **Step 1:** Implement the port and the env.
- [ ] **Step 2:** Run `pio run -e teensy41`. Expected: SUCCESS. Also rerun `pio run -e esp32dev` and expect it to still succeed.
- [ ] **Step 3:** Hardware check: `HELLO`, then `CHECK 128 i8-cmsisnn gelu` and `CHECK 128 i8-portable gelu`. Expected: identical `Y` lines, matching `expected_i8_gelu`. This is the device-side bit-exactness check. Then `RUN 256 f32-portable relu ocram 0 0 same 2000 1000 50`. Expected: samples, not NOFIT.
- [ ] **Step 4:** Commit: `feat(firmware): Teensy 4.1 port with CMSIS-NN kernel`.

---

### Task 11: Host protocol, device driver and sweep (`mlpbench sweep`)

**Files:**
- Create: `tools/bench/mlpbench/protocol.py`, `tools/bench/mlpbench/device.py`, `tools/bench/mlpbench/sweep.py`
- Modify: `tools/bench/mlpbench/cli.py`
- Test: `tools/bench/tests/test_protocol.py`, `tools/bench/tests/test_sweep.py`

**Interfaces:**
- Consumes: `RunConfig`, `expand_matrix`, `load_config` (Task 2), `emit_all` (Task 4), `forward_i8`, `error_stats` (Task 3).
- Produces:
  - `format_run(rc: RunConfig, cfg) -> str`
  - `parse_hello(lines) -> DeviceInfo(board, chip, cpu_hz, overhead_cycles, fixture_hash, compiler, flags)`
  - `parse_check(lines, n_out) -> np.ndarray (16, n_out)`
  - `parse_run(lines, samples, batch) -> RunResult`, where `RunResult` is `(status: "ok"|"nofit"|"unsupported", e2e: np.ndarray[uint32], kern: np.ndarray[uint32], fires:int, duration_cycles:int, nofit:(int,int)|None, reason:str|None)`. It raises `ProtocolError` on a count mismatch, a missing DONE or OK, or an unparsable line.
  - `class Device` with `open(port, baud, boot_timeout_s=5.0)`, which retries HELLO until it succeeds, absorbing the ESP32 reset on open. Methods: `hello()`, `check(rc)`, `run(rc) -> RunResult`, and `send(line) -> list[str]` (reads until `OK` or `ERR`).
  - `sweep(cfg, board, port, out_dir, flash: bool, quick: bool) -> Path`:
    1. `emit_all` (abort if the hash differs from the committed headers and `--flash` wasn't given).
    2. Optionally `pio run -e <env> -t upload`.
    3. HELLO; abort with `"firmware fixture_hash X != local Y; re-run with --flash"` on a mismatch.
    4. CHECK every (H, kernel, act): f32 must be within 1e-5 relative; i8 must be bit-exact (compare dequantized values exactly). Store `error_stats` against f32 for the i8 entries.
    5. RUN every RunConfig, retrying once on `ProtocolError`.
    6. Append to `results/<board>/<run_id>/samples.csv` with columns `board,hidden,kernel,activation,placement,rate_hz,body_us,core,batch,pass,input_idx,e2e_cycles,e2e_us,kern_cycles,kern_us`.
    7. Write `meta.json` with device info, git commit, the config snapshot, per-run `fires`/`duration_cycles`, the NOFIT and UNSUPPORTED lists, accuracy, and `pio` and framework versions from `pio pkg list`.
    - `quick=True` uses samples=1000, H ∈ {64}, rates ∈ {0, 10000}.
    - Passing an existing `out_dir` resumes: configs already in `samples.csv` or in the meta NOFIT/UNSUPPORTED lists are skipped.
  - CLI: `mlpbench sweep --board esp32 --port /dev/ttyUSB0 [--flash] [--quick] [--resume DIR]`.

- [ ] **Step 1:** Write the failing tests. They use a fake line source, with no hardware.
  - `test_format_run_isolation`: gives `"RUN 64 f32-portable relu ram 0 0 same 10000 1000 50"`.
  - `test_parse_run_ok`: 2 batches × 3 samples parse to arrays of length 6 with `fires` set.
  - `test_parse_run_rejects_short_batch`: 5 S lines with samples=6 raises `ProtocolError`.
  - `test_parse_run_rejects_missing_done`: raises `ProtocolError`.
  - `test_parse_run_nofit`: `status == "nofit"`, `nofit == (305184, 98304)`.
  - `test_hash_mismatch_aborts`: a fake device whose HELLO returns a different hash makes `sweep` raise `SystemExit` with a message containing `--flash`.
  - `test_sweep_resume_skips_completed`: a fake device records the RUN commands it receives. Run a quick sweep, cut it off after 3 runs (the fake raises), and resume. The resume sends no RUN for those 3 configs, and the CSV has no duplicate rows.
  - `test_sweep_check_bitexact_failure_aborts`: a fake CHECK with one i8 value off by one LSB aborts before any RUN.
- [ ] **Step 2:** Run `uv run pytest tools/bench/tests/test_protocol.py tools/bench/tests/test_sweep.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. Write the CSV incrementally, once per completed RunConfig, so a crash loses at most one config.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Hardware check: `uv run mlpbench sweep --board esp32 --port /dev/ttyUSB0 --quick`. Expected: it completes, and `samples.csv` row count = Σ samples over the ok runs.
- [ ] **Step 6:** Commit: `feat(bench): serial driver and resumable sweep`.

---

### Task 12: Report (`mlpbench report`)

**Files:**
- Create: `tools/bench/mlpbench/report.py`
- Modify: `tools/bench/mlpbench/cli.py`
- Test: `tools/bench/tests/test_report.py`

**Interfaces:**
- Consumes: `samples.csv` and `meta.json` (Task 11).
- Produces:
  - `summarize(df: pd.DataFrame, meta: dict, headroom: float) -> pd.DataFrame`. One row per RunConfig, with columns `min, p50, p99, p999, max` (µs and cycles, e2e) plus `kern_p50_us`, `max_safe_hz = headroom / (p999_us·1e-6)`, `isr_flag: bool`, `max_abs_err`, `rel_rms_err`.
  - `flag_isr(fires, rate_hz, duration_cycles, cpu_hz, tol=0.05) -> bool`
  - `write_report(run_dir: Path, headroom: float) -> Path` writes `report.md` and `plots/*.png` in `run_dir`. The report contains:
    - an isolation table (H × kernel × act × placement);
    - disturbance inflation (p99.9 under disturbance ÷ isolation p99.9);
    - float-vs-int8 e2e speedup alongside the int8 error;
    - a "does not fit" section.
    - Plots: latency vs H per kernel/act; inflation heatmap; speedup bars. Board comparison is `write_comparison(run_dirs: list[Path], out: Path)`, which overlays isolation p50/p99.9 for each board.
  - CLI: `mlpbench report DIR [DIR...]` (several dirs also writes the comparison).

- [ ] **Step 1:** Write the failing tests on a synthetic DataFrame:
  - `test_quantiles`: samples 1..1000 µs give p50 = 500.5 and max = 1000.
  - `test_max_safe_hz`: p999 = 100 µs with headroom 0.5 gives 5000 Hz.
  - `test_flag_isr_rate_mismatch`: fires = 900 with rate × duration = 1000 → True; 980 → False.
  - `test_report_lists_nofit`: a meta with one NOFIT entry gives a `report.md` containing "does not fit" and that config.
  - `test_speedup_uses_e2e`: the speedup column is computed from the e2e p50, not the kern p50.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement with pandas and matplotlib (Agg backend).
- [ ] **Step 4:** Run the tests. Expected: PASS. Then run `uv run mlpbench report results/esp32/<quick run>` and check that the report opens and the tables are filled in.
- [ ] **Step 5:** Commit: `feat(bench): summary report and plots`.

---

### Task 13: Latency model export and sampler

**Files:**
- Create: `tools/bench/mlpbench/model_export.py`, `python/robotools/latency_model.py`
- Modify: `tools/bench/mlpbench/report.py` (`write_report` also calls `export_model`)
- Test: `tools/bench/tests/test_model_export.py`, `python/tests/test_latency_model.py`

**Interfaces:**
- Consumes: the `summarize` inputs (Task 12).
- Produces:
  - `QUANTILE_LEVELS = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9, 100]`
  - `export_model(df, meta, out: Path) -> Path`. It writes `latency_model.json`:
    - `{"schema_version": 1, "board", "chip", "cpu_hz", "unit": "us", "quantile_levels": [...], "configs": [...]}`
    - each config is `{"hidden", "kernel", "activation", "placement", "rate_hz", "body_us", "core", "n", "flagged", "quantiles_us": [...]}`, built from **e2e** µs. NOFIT and UNSUPPORTED are excluded.
  - `robotools.latency_model.LatencyModel.load(path) -> LatencyModel`
  - `.keys() -> list[dict]`
  - `.sampler(**key) -> LatencySampler`. Raises `KeyError` listing the near matches if not found.
  - `LatencySampler.sample(rng: np.random.Generator, size=None) -> float | np.ndarray`, drawing µs by inverse-CDF linear interpolation: `u ~ U(0,100)`, then `np.interp(u, levels, quantiles)`.
  - `robotools` is a dependency-light package (numpy only) and must not import `mlpbench`.

- [ ] **Step 1:** Write the failing tests:
  - `test_model_excludes_nofit`: a NOFIT config is absent from `configs`.
  - `test_model_uses_e2e`: the quantiles come from the e2e column when e2e ≠ kern.
  - `test_schema_version`: `schema_version == 1` and `quantile_levels` matches the constant.
  - `test_sampler_bounds`: every sample of 10k lies in [q0, q100].
  - `test_sampler_median`: the sample median is within 2% of the stored p50 for a synthetic model.
  - `test_unknown_key_raises`: `KeyError`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all PASS.
- [ ] **Step 5:** Commit: `feat: latency model export and robotools sampler`.

---

### Task 14: Full sweeps and acceptance

**Files:**
- Create: `tools/bench/README.md`. Keep it to half a page: generate, flash, sweep, report, resume, adding a board.

- [ ] **Step 1:** Run `uv run mlpbench sweep --board esp32 --port /dev/ttyUSB0 --flash`. Expected: it completes. `meta.json` lists f32 2×256 RAM as NOFIT, and has no unexpected UNSUPPORTED entries.
- [ ] **Step 2:** Run the Teensy sweep: `uv run mlpbench sweep --board teensy41 --port /dev/ttyACM0 --flash`.
- [ ] **Step 3:** Repeatability: rerun the isolation subset (`--only-isolation`, a flag added to `sweep` in this step) on the ESP32. Every config's p50 must be within 3% of the first run. If not, investigate before accepting.
- [ ] **Step 4:** Run `uv run mlpbench report results/esp32/<id> results/teensy41/<id>`. Expected: two reports, two `latency_model.json` files, and a comparison. Check:
  - the ISR flag rate is low;
  - i8 error is reported next to every i8 speedup;
  - `git diff --stat` for Task 10 touched only the allowed files, which confirms the spec §9 "new board" criterion.
- [ ] **Step 5:** Commit the README. Ask the user whether `results/` should be committed; it's gitignored by default.
