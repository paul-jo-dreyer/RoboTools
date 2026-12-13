import json

import numpy as np
import pandas as pd
import pytest

from mlpbench.cli import main as cli_main
from mlpbench.report import flag_isr, summarize, write_comparison, write_report

CPU = 240_000_000
KEYS = ["board", "hidden", "kernel", "activation", "placement", "rate_hz", "body_us", "core"]


def make_df(us, *, hidden=64, kernel="f32-portable", act="relu", placement="ram", rate=0,
            body=0, core="same", kern_us=None, board="esp32"):
    us = np.asarray(us, dtype=float)
    kern = us if kern_us is None else np.asarray(kern_us, dtype=float)
    n = len(us)
    return pd.DataFrame({
        "board": board, "hidden": hidden, "kernel": kernel, "activation": act,
        "placement": placement, "rate_hz": rate, "body_us": body, "core": core,
        "batch": 0, "pass": range(n), "input_idx": 0,
        "e2e_cycles": (us * CPU / 1e6).round().astype(int), "e2e_us": us,
        "kern_cycles": (kern * CPU / 1e6).round().astype(int), "kern_us": kern})


def run_entry(n, *, hidden=64, kernel="f32-portable", act="relu", placement="ram", rate=0,
              body=0, core="same", fires=0, duration=None, board="esp32"):
    duration = duration if duration is not None else n * 1000 * CPU // 1_000_000
    exp = rate * duration / CPU
    return {"board": board, "hidden": hidden, "kernel": kernel, "activation": act,
            "placement": placement, "rate_hz": rate, "body_us": body, "core": core,
            "samples": n, "batch": n, "warmup": 50, "fires": fires,
            "duration_cycles": duration, "expected_fires": exp,
            "fires_ratio": fires / exp if exp else None}


def make_meta(runs=(), nofit=(), unsupported=(), failed=(), accuracy=None, status="complete"):
    return {"run_id": "T1", "board": "esp32", "profile": "quick", "only_isolation": False,
            "fixture_hash": "abcd1234", "status": status,
            "device": {"board": "esp32", "chip": "ESP32-X", "cpu_hz": CPU,
                       "compiler": "gcc-14", "flags": "-O2,fast_code=iram,libm=flash",
                       "fixture_hash": "abcd1234", "extra": {"ram_cap": "110512"}},
            "git": {"commit": "deadbeefcafe", "dirty": False},
            "notes": ["ISR costs about 4 us beyond body_us.", "FreeRTOS 1 kHz tick on core 1."],
            "accuracy": accuracy or {}, "runs": list(runs), "nofit": list(nofit),
            "unsupported": list(unsupported), "failed": list(failed)}


def write_run(d, df, meta):
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "samples.csv", index=False)
    (d / "meta.json").write_text(json.dumps(meta))


def test_quantiles():
    df = make_df(np.arange(1, 1001))
    s = summarize(df, make_meta([run_entry(1000)]), 0.5)
    r = s.iloc[0]
    assert r["p50_us"] == pytest.approx(500.5)
    assert r["max_us"] == 1000
    assert r["min_us"] == 1
    assert r["n"] == 1000
    assert r["p50_cycles"] == pytest.approx(500.5 * CPU / 1e6, rel=1e-6)


def test_max_safe_hz():
    df = make_df([100.0] * 1000)
    s = summarize(df, make_meta([run_entry(1000)]), 0.5)
    assert s.iloc[0]["p999_us"] == pytest.approx(100.0)
    assert s.iloc[0]["max_safe_hz"] == pytest.approx(5000.0)


def test_flag_isr_rate_mismatch():
    # rate x duration = 1000 expected fires
    assert flag_isr(900, 10_000, CPU // 10, CPU) is True
    assert flag_isr(980, 10_000, CPU // 10, CPU) is False
    assert flag_isr(0, 0, 1000, CPU) is False


def test_isr_flag_in_summary():
    d = CPU // 10
    runs = [run_entry(1000, rate=10_000, body=5, fires=900, duration=d)]
    s = summarize(make_df([10.0] * 1000, rate=10_000, body=5), make_meta(runs), 0.5)
    assert bool(s.iloc[0]["isr_flag"]) is True


def test_speedup_uses_e2e(tmp_path):
    f32 = make_df([1000.0] * 1000)
    # e2e 250 us, but the kernel alone is only 100 us: speedup must be 4x, not 10x
    i8 = make_df([250.0] * 1000, kernel="i8-portable", kern_us=[100.0] * 1000)
    meta = make_meta([run_entry(1000), run_entry(1000, kernel="i8-portable")],
                     accuracy={"64/i8-portable/relu": {"bitexact": True, "max_abs": 0.02,
                                                       "rel_rms": 0.03}})
    d = tmp_path / "run"
    write_run(d, pd.concat([f32, i8]), meta)
    from mlpbench.report import speedup_table
    s = speedup_table(summarize(pd.concat([f32, i8]), meta, 0.5))
    assert s.iloc[0]["speedup"] == pytest.approx(4.0)
    assert s.iloc[0]["max_abs_err"] == pytest.approx(0.02)
    md = write_report(d, 0.5).read_text()
    assert "4.00x" in md and "10.00x" not in md


def test_report_lists_nofit(tmp_path):
    nofit = {"board": "esp32", "hidden": 256, "kernel": "f32-portable", "activation": "gelu",
             "placement": "ram", "rate_hz": 0, "body_us": 0, "core": "same",
             "bytes_needed": 300000, "capacity": 110512}
    d = tmp_path / "run"
    write_run(d, make_df([100.0] * 1000), make_meta([run_entry(1000)], nofit=[nofit]))
    p = write_report(d, 0.5)
    md = p.read_text()
    assert "does not fit" in md
    assert "300,000" in md and "110,512" in md
    assert "gelu" in md.split("does not fit", 1)[1]
    assert (d / "plots").is_dir()


def test_report_header_and_n(tmp_path):
    d = tmp_path / "run"
    write_run(d, make_df(np.arange(1, 501)), make_meta([run_entry(500)]))
    md = write_report(d, 0.5).read_text()
    for s in ["ESP32-X", "gcc-14", "fast_code=iram", "abcd1234", "T1", "deadbeefcafe",
              "quick", "240", "ISR costs about 4 us", "FreeRTOS", "ram_cap", "≈max"]:
        assert s in md, s


def test_sparse_sweep_degrades(tmp_path):
    # isolation only, f32 only: inflation and speedup say so, nothing crashes
    d = tmp_path / "run"
    write_run(d, make_df([100.0] * 1000), make_meta([run_entry(1000)]))
    md = write_report(d, 0.5).read_text()
    assert "no disturbance runs in this sweep" in md
    assert "no int8 runs" in md


def test_inflation_and_flag(tmp_path):
    iso = make_df([100.0] * 1000)
    dist = make_df([100.0] * 990 + [300.0] * 10, rate=10_000, body=5)
    d_cycles = CPU // 10
    meta = make_meta([run_entry(1000),
                      run_entry(1000, rate=10_000, body=5, fires=900, duration=d_cycles)])
    d = tmp_path / "run"
    write_run(d, pd.concat([iso, dist]), meta)
    from mlpbench.report import inflation_table
    t = inflation_table(summarize(pd.concat([iso, dist]), meta, 0.5))
    assert t.iloc[0]["inflation_p999"] == pytest.approx(3.0)
    md = write_report(d, 0.5).read_text()
    assert "3.00x" in md and "FLAG" in md
    assert (d / "plots" / "inflation.png").exists()


def test_comparison_and_cli(tmp_path):
    dirs = []
    for b, scale in (("esp32", 1.0), ("teensy41", 0.1)):
        d = tmp_path / b / "r1"
        df = pd.concat([make_df(np.full(1000, 100.0 * scale * h / 64), hidden=h, board=b)
                        for h in (64, 128)])
        meta = make_meta([run_entry(1000, hidden=h, board=b) for h in (64, 128)])
        meta["board"] = b
        write_run(d, df, meta)
        dirs.append(d)
    out = tmp_path / "cmp"
    write_comparison(dirs, out)
    assert (out / "comparison.png").exists() and (out / "comparison.md").exists()
    assert cli_main(["report", *map(str, dirs), "--out", str(out)]) == 0
    assert (dirs[0] / "report.md").exists() and (dirs[1] / "report.md").exists()


def test_report_writes_all_figures_and_drops_stale(tmp_path):
    # f32 in ram and flash, int8 in ram; one disturbance run; one NOFIT setup
    parts = [make_df([100.0] * 1000), make_df([400.0] * 1000, placement="flash"),
             make_df([250.0] * 1000, kernel="i8-portable"),
             make_df([110.0] * 1000, rate=10_000, body=5)]
    runs = [run_entry(1000), run_entry(1000, placement="flash"),
            run_entry(1000, kernel="i8-portable"),
            run_entry(1000, rate=10_000, body=5, fires=100, duration=CPU // 100)]
    nofit = [{"board": "esp32", "hidden": 256, "kernel": "f32-portable", "activation": "relu",
              "placement": "ram", "rate_hz": 0, "body_us": 0, "core": "same",
              "bytes_needed": 300000, "capacity": 110512}]
    d = tmp_path / "run"
    write_run(d, pd.concat(parts), make_meta(runs, nofit=nofit))
    (d / "plots").mkdir()
    (d / "plots" / "speedup.png").write_bytes(b"old")
    md = write_report(d, 0.5).read_text()
    for f in ["latency_vs_h.png", "safe_rate.png", "inflation.png", "int8_vs_float.png"]:
        assert (d / "plots" / f).stat().st_size > 1000, f
        assert f"(plots/{f})" in md, f
    assert not (d / "plots" / "speedup.png").exists()


def test_int8_vs_best_float_uses_fastest_float_placement():
    from mlpbench.plots import int8_vs_best_float
    iso = pd.DataFrame([
        {"hidden": 128, "activation": "relu", "kernel": "f32-portable", "placement": "ram",
         "p50_us": 400.0},
        {"hidden": 128, "activation": "relu", "kernel": "f32-portable", "placement": "flash",
         "p50_us": 10000.0},
        {"hidden": 128, "activation": "relu", "kernel": "i8-portable", "placement": "flash",
         "p50_us": 1000.0},
    ])
    r = int8_vs_best_float(iso)
    assert len(r) == 1 and r.iloc[0]["f32_placement"] == "ram"
    assert r.iloc[0]["ratio"] == pytest.approx(0.4)  # int8 in flash is 2.5x slower than f32 ram
