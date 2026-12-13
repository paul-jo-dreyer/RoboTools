"""`mlpbench report`: turn a raw sweep (samples.csv + meta.json) into tables, plots, report.md.

Every section tolerates a partial sweep (isolation only, no int8, no disturbance, ...) and says
so instead of failing. n per config comes from meta.json runs[]; with n < 1000 the p99.9 is
effectively the maximum and is marked "≈max".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots as P

KEYS = ["board", "hidden", "kernel", "activation", "placement", "rate_hz", "body_us", "core"]
ISO_KEYS = ["board", "hidden", "kernel", "activation", "placement"]
P999_MIN_N = 1000
STD_RATES_HZ = [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]
QUANT = {"min": 0, "p50": 50, "p99": 99, "p999": 99.9, "max": 100}


def flag_isr(fires, rate_hz, duration_cycles, cpu_hz, tol: float = 0.05) -> bool:
    """True when the ISR fired more than `tol` away from rate_hz x timed duration."""
    expected = rate_hz * duration_cycles / cpu_hz
    if expected <= 0:
        return False
    return abs(fires - expected) / expected > tol


def _key(d) -> tuple:
    return tuple(str(d[k]) for k in KEYS)


def _is_i8(kernel: str) -> bool:
    return str(kernel).startswith("i8")


def summarize(df: pd.DataFrame, meta: dict, headroom: float) -> pd.DataFrame:
    """One row per RunConfig: e2e quantiles in us and cycles, kern p50, max_safe_hz, ISR flag,
    n/batch/fires from meta, int8 error from meta['accuracy']."""
    runs = {_key(r): r for r in meta.get("runs", [])}
    acc = meta.get("accuracy", {})
    cpu_hz = (meta.get("device") or {}).get("cpu_hz")
    rows = []
    if len(df):
        for key, g in df.groupby(KEYS, sort=True):
            row = dict(zip(KEYS, key))
            run = runs.get(_key(row), {})
            us, cyc = g["e2e_us"].to_numpy(float), g["e2e_cycles"].to_numpy(float)
            for name, q in QUANT.items():
                row[f"{name}_us"] = float(np.percentile(us, q))
                row[f"{name}_cycles"] = float(np.percentile(cyc, q))
            row["kern_p50_us"] = float(np.median(g["kern_us"]))
            row["kern_p50_cycles"] = float(np.median(g["kern_cycles"]))
            row["n"] = int(run.get("samples", len(g)))
            row["batch"] = run.get("batch")
            row["fires"] = run.get("fires")
            row["fires_ratio"] = run.get("fires_ratio")
            row["max_safe_hz"] = headroom / (row["p999_us"] * 1e-6) if row["p999_us"] > 0 \
                else float("nan")
            row["isr_flag"] = bool(
                row["rate_hz"] and run and cpu_hz
                and flag_isr(run["fires"], row["rate_hz"], run["duration_cycles"], cpu_hz))
            a = acc.get(f"{row['hidden']}/{row['kernel']}/{row['activation']}", {})
            row["max_abs_err"] = a.get("max_abs", float("nan")) if _is_i8(row["kernel"]) \
                else float("nan")
            row["rel_rms_err"] = a.get("rel_rms", float("nan")) if _is_i8(row["kernel"]) \
                else float("nan")
            rows.append(row)
    cols = KEYS + [f"{n}_{u}" for n in QUANT for u in ("us", "cycles")] + [
        "kern_p50_us", "kern_p50_cycles", "n", "batch", "fires", "fires_ratio", "max_safe_hz",
        "isr_flag", "max_abs_err", "rel_rms_err"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(KEYS, kind="stable").reset_index(drop=True) if len(out) else out


def isolation_rows(s: pd.DataFrame) -> pd.DataFrame:
    return s[(s["rate_hz"] == 0) & (s["body_us"] == 0)].reset_index(drop=True)


def inflation_table(s: pd.DataFrame) -> pd.DataFrame:
    """Disturbance rows with their isolation baseline: p99.9 and p50 ratios."""
    iso = isolation_rows(s)[ISO_KEYS + ["p50_us", "p999_us"]].rename(
        columns={"p50_us": "iso_p50_us", "p999_us": "iso_p999_us"})
    dist = s[(s["rate_hz"] > 0) | (s["body_us"] > 0)]
    t = dist.merge(iso, on=ISO_KEYS, how="left")
    t["inflation_p999"] = t["p999_us"] / t["iso_p999_us"]
    t["inflation_p50"] = t["p50_us"] / t["iso_p50_us"]
    return t.reset_index(drop=True)


def speedup_table(s: pd.DataFrame) -> pd.DataFrame:
    """Isolation e2e p50: f32-portable / each int8 kernel, same H, activation, placement."""
    iso = isolation_rows(s)
    f32 = iso[iso["kernel"].str.startswith("f32")][
        ["board", "hidden", "activation", "placement", "p50_us"]].rename(
        columns={"p50_us": "f32_p50_us"})
    i8 = iso[iso["kernel"].map(_is_i8)]
    t = i8.merge(f32, on=["board", "hidden", "activation", "placement"], how="inner")
    t["speedup"] = t["f32_p50_us"] / t["p50_us"]
    return t.sort_values(["hidden", "activation", "kernel", "placement"]).reset_index(drop=True)


# ------------------------------------------------------------------ formatting

def _f(v, nd=1) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:,.{nd}f}"


def _md_table(headers: list[str], rows: list[list], left: int = 0) -> str:
    """Markdown table; the first `left` columns are left-aligned (text), the rest numeric."""
    left = left or next((i for i, h in enumerate(headers) if h in _NUMERIC_FIRST), len(headers))
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" if i < left else "---:"
                                                           for i, _ in enumerate(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


_NUMERIC_FIRST = {"n", "p50 us", "min us", "rate Hz", "f32 p50 us", "bytes needed"}


def _std_rate(hz: float) -> str:
    ok = [r for r in STD_RATES_HZ if r <= hz]
    return f"{max(ok):,} Hz" if ok else "<100 Hz"


def _p999(r) -> str:
    return "≈max" if r["n"] < P999_MIN_N else _f(r["p999_us"])


def _flash_note(r) -> str:
    return "" if not r["isr_flag"] else " FLAG"


# ------------------------------------------------------------------ plots

# ------------------------------------------------------------------ report

def _load(run_dir: Path) -> tuple[pd.DataFrame, dict]:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    csv = run_dir / "samples.csv"
    df = pd.read_csv(csv) if csv.exists() and csv.stat().st_size else pd.DataFrame(columns=KEYS + [
        "e2e_cycles", "e2e_us", "kern_cycles", "kern_us"])
    return df, meta


def _header(meta: dict, headroom: float) -> str:
    dev, git = meta.get("device") or {}, meta.get("git") or {}
    commit = (git.get("commit") or "unknown")[:12] + (" (dirty)" if git.get("dirty") else "")
    cpu = dev.get("cpu_hz")
    rows = [
        ("board", dev.get("board", meta.get("board"))),
        ("chip", dev.get("chip", "unknown")),
        ("cpu", f"{cpu / 1e6:g} MHz ({cpu:,} Hz)" if cpu else "unknown"),
        ("compiler", dev.get("compiler", "unknown")),
        ("flags", f"`{dev.get('flags', 'unknown')}`"),
        ("fixture hash", f"`{meta.get('fixture_hash')}`"),
        ("run id", meta.get("run_id")),
        ("profile", meta.get("profile") or "full"),
        ("only isolation", meta.get("only_isolation")),
        ("sweep status", meta.get("status")),
        ("git commit", commit),
        ("headroom", f"{headroom:g} (max safe rate = headroom / p99.9 pass time)"),
    ]
    rows += [(f"device {k}", v) for k, v in (dev.get("extra") or {}).items()]
    return _md_table(["", ""], [[k, v] for k, v in rows])


def write_report(run_dir: Path, headroom: float) -> Path:
    run_dir = Path(run_dir)
    df, meta = _load(run_dir)
    s = summarize(df, meta, headroom)
    plots = run_dir / "plots"
    plots.mkdir(exist_ok=True)
    for old in plots.glob("*.png"):  # figures are regenerated; drop renamed ones
        old.unlink()
    board = (meta.get("device") or {}).get("board") or meta.get("board")
    L: list[str] = [f"# MLP forward-pass benchmark: {board}, run {meta.get('run_id')}", "",
                    _header(meta, headroom), ""]
    if meta.get("status") != "complete":
        L += [f"> The sweep status is `{meta.get('status')}`: results below are partial.", ""]
    if meta.get("notes"):
        L += ["**Notes**", ""] + [f"- {n}" for n in meta["notes"]] + [""]

    # ---- isolation
    iso = isolation_rows(s)
    L += ["## Isolation: time per pass", "",
          "End-to-end (e2e) time of one forward pass, no disturbance interrupt. `n` is the "
          "number of timed passes. p99.9 needs n >= 1000 to mean anything: below that it is "
          "shown as `≈max` (and `max safe rate` is computed from the max). `kern p50` is the "
          "kernel alone, without input quantize / output dequantize (int8 only). "
          "`max safe rate` = headroom / p99.9 pass time; `std rate` is the highest of "
          "100/200/500 Hz, 1/2/5/10/20/50 kHz not above it.", ""]
    if iso.empty:
        L += ["No isolation runs in this sweep.", ""]
    else:
        rows = []
        for r in iso.itertuples(index=False):
            r = r._asdict()
            rows.append([r["hidden"], r["activation"], r["kernel"], r["placement"], r["n"],
                         _f(r["p50_us"]), f"{r['p50_cycles']:,.0f}", _f(r["p99_us"]), _p999(r),
                         f"{r['p999_cycles']:,.0f}" if r["n"] >= P999_MIN_N else "≈max",
                         _f(r["max_us"]),
                         _f(r["kern_p50_us"]) if _is_i8(r["kernel"]) else "—",
                         f"{r['max_safe_hz']:,.0f}", _std_rate(r["max_safe_hz"])])
        L += [_md_table(["H", "act", "kernel", "placement", "n", "p50 us", "p50 cycles",
                         "p99 us", "p99.9 us", "p99.9 cycles", "max us", "kern p50 us",
                         "max safe rate Hz", "std rate"], rows), ""]
        det = [[r.hidden, r.activation, r.kernel, r.placement, _f(r.min_us),
                f"{r.min_cycles:,.0f}", f"{r.p99_cycles:,.0f}", f"{r.max_cycles:,.0f}"]
               for r in iso.itertuples()]
        L += ["Extra detail (min and the remaining cycle counts):", "",
              _md_table(["H", "act", "kernel", "placement", "min us", "min cycles",
                         "p99 cycles", "max cycles"], det), ""]
        board = meta.get("board", "")
        P.plot_latency(iso, plots / "latency_vs_h.png", f"{board}: time per pass, isolation")
        L += ["![Time per pass vs network width, by kernel and placement]"
              "(plots/latency_vs_h.png)", ""]
        nofit_iso = [x for x in meta.get("nofit", [])
                     if not x.get("rate_hz") and not x.get("body_us")]
        P.plot_safe_rate(iso, nofit_iso, plots / "safe_rate.png", headroom,
                         f"{board}: max safe loop rate, isolation")
        L += [f"Max safe loop rate = {headroom:g} / isolation p99.9 (a pass uses at most "
              f"{headroom:.0%} of the loop period). Under a same-core interrupt divide by its "
              "slowdown in the next section. Configs with n < 1000 use the max instead of "
              "p99.9.", "",
              "![Max safe loop rate per setup](plots/safe_rate.png)", ""]

    # ---- disturbance inflation
    L += ["## Disturbance inflation", ""]
    infl = inflation_table(s)
    if infl.empty:
        L += ["no disturbance runs in this sweep.", ""]
    else:
        L += ["p99.9 (and p50) under a periodic interrupt divided by the same config in "
              "isolation. `FLAG` = the ISR fired more than 5% away from rate x timed "
              "duration, so the disturbance was not what its label says.", ""]
        rows = [[r.hidden, r.activation, r.kernel, r.placement, r.rate_hz, r.body_us, r.core,
                 r.n, _f(r.p50_us), _p999(r._asdict()), _f(r.iso_p999_us),
                 "—" if np.isnan(r.inflation_p999) else f"{r.inflation_p999:.2f}x",
                 "—" if np.isnan(r.inflation_p50) else f"{r.inflation_p50:.2f}x",
                 "—" if r.fires_ratio is None or pd.isna(r.fires_ratio)
                 else f"{r.fires_ratio:.3f}" + _flash_note(r._asdict())]
                for r in infl.itertuples()]
        L += [_md_table(["H", "act", "kernel", "placement", "rate Hz", "body us", "core", "n",
                         "p50 us", "p99.9 us", "iso p99.9 us", "p99.9 inflation",
                         "p50 inflation", "fires/expected"], rows), ""]
        P.plot_inflation(infl, plots / "inflation.png")
        L += ["![Slowdown from periodic interrupts](plots/inflation.png)", ""]

    # ---- speedup
    L += ["## int8 vs float (isolation, e2e p50)", ""]
    sp = speedup_table(s)
    if sp.empty:
        L += ["no int8 runs in this sweep (or no matching f32 baseline)."
              if not iso.empty else "no int8 runs in this sweep.", ""]
    else:
        L += ["Speedup = f32-portable e2e p50 / int8 e2e p50, same H, activation and "
              "placement. e2e includes input quantize and output dequantize. Error is int8 "
              "device output vs the float reference on the CHECK inputs (max abs; relative "
              "RMS).", ""]
        rows = [[r.hidden, r.activation, r.kernel, r.placement, _f(r.f32_p50_us),
                 _f(r.p50_us), f"{r.speedup:.2f}x", _f(r.kern_p50_us),
                 _f(r.max_abs_err, 4), _f(r.rel_rms_err, 4)] for r in sp.itertuples()]
        L += [_md_table(["H", "act", "kernel", "placement", "f32 p50 us", "int8 p50 us",
                         "speedup", "int8 kern p50 us", "max abs err", "rel rms err"], rows), ""]
        P.plot_int8_vs_float(iso, plots / "int8_vs_float.png")
        L += ["The plot compares each int8 setup with the fastest float32 setup that fits for "
              "the same network, which can be a different placement than the table's.", "",
              "![int8 vs the fastest float32 setup](plots/int8_vs_float.png)", ""]

    # ---- nofit
    L += ["## What does not fit", ""]
    nofit, unsup, failed = meta.get("nofit", []), meta.get("unsupported", []), \
        meta.get("failed", [])
    desc = lambda r: [r["hidden"], r["activation"], r["kernel"], r["placement"],
                      r["rate_hz"], r["body_us"], r["core"]]
    hd = ["H", "act", "kernel", "placement", "rate Hz", "body us", "core"]
    if nofit:
        L += ["Configs whose weights/buffers exceed the placement's capacity (NOFIT); "
              "no measurements exist for them.", "",
              _md_table(hd + ["bytes needed", "capacity"],
                        [desc(r) + [f"{r['bytes_needed']:,}", f"{r['capacity']:,}"]
                         for r in nofit]), ""]
    else:
        L += ["No config was reported NOFIT.", ""]
    if unsup:
        L += ["**Unsupported** (the firmware cannot run this combination):", "",
              _md_table(hd + ["reason"], [desc(r) + [r.get("reason", "")] for r in unsup]), ""]
    if failed:
        L += ["**Failed** (protocol errors after retries; no data):", "",
              _md_table(hd, [desc(r) for r in failed]), ""]

    from .model_export import export_model  # late: model_export imports this module
    export_model(df, meta, run_dir / "latency_model.json")
    out = run_dir / "report.md"
    out.write_text("\n".join(L) + "\n")
    return out


# ------------------------------------------------------------------ comparison

def write_comparison(run_dirs: list[Path], out: Path, headroom: float | None = None) -> Path:
    """Overlay isolation p50/p99.9 of several boards. `out` is a directory that gets
    comparison.png and comparison.md."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for d in run_dirs:
        df, meta = _load(Path(d))
        hr = headroom if headroom is not None else 0.5
        iso = isolation_rows(summarize(df, meta, hr))
        iso["board"] = (meta.get("device") or {}).get("board") or meta.get("board")
        frames.append(iso)
    iso = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    iso["series"] = iso["board"] + " / " + iso["placement"]
    P.plot_comparison(iso, out / "comparison.png")

    series = sorted(iso["series"].unique())
    piv = iso.pivot_table(index=["hidden", "activation", "kernel"], columns="series",
                          values=["p50_us", "p999_us"], aggfunc="first")
    hdr = ["H", "act", "kernel"] + [f"{s} {m}" for s in series for m in ("p50 us", "p99.9 us")]
    rows = []
    for (h, a, k), _ in piv.iterrows():
        r = [h, a, k]
        for s_ in series:
            for m in ("p50_us", "p999_us"):
                try:
                    r.append(_f(piv.loc[(h, a, k), (m, s_)]))
                except KeyError:
                    r.append("—")
        rows.append(r)
    md = ["# Board comparison (isolation, e2e)", "",
          "Runs: " + ", ".join(f"`{d}`" for d in run_dirs), "",
          "p99.9 of runs with n < 1000 is effectively the max.", "",
          _md_table(hdr, rows), "", "![comparison](comparison.png)", ""]
    (out / "comparison.md").write_text("\n".join(md))
    return out / "comparison.md"
