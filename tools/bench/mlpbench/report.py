"""`mlpbench report`: turn a raw sweep (samples.csv + meta.json) into tables, plots, report.md.

Every section tolerates a partial sweep (isolation only, no int8, no disturbance, ...) and says
so instead of failing. n per config comes from meta.json runs[]; with n < 1000 the p99.9 is
effectively the maximum and is marked "≈max".
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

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

def _combo_colors(labels: list[str]) -> dict[str, tuple]:
    cmap = plt.get_cmap("tab10")
    return {l: cmap(i % 10) for i, l in enumerate(labels)}


def _plot_latency(s: pd.DataFrame, path: Path, title: str = "") -> None:
    iso = isolation_rows(s)
    acts = sorted(iso["activation"].unique())
    fig, axes = plt.subplots(1, max(1, len(acts)), figsize=(4.5 * max(1, len(acts)), 4.2),
                             squeeze=False, sharey=True)
    iso = iso.assign(combo=iso["kernel"] + " / " + iso["placement"])
    colors = _combo_colors(sorted(iso["combo"].unique()))
    for ax, act in zip(axes[0], acts):
        for combo, g in iso[iso["activation"] == act].groupby("combo"):
            g = g.sort_values("hidden")
            ax.plot(g["hidden"], g["p50_us"], "o-", color=colors[combo], label=combo)
            ax.plot(g["hidden"], g["p999_us"], "s--", color=colors[combo], alpha=0.6, ms=3)
        ax.set(xscale="log", yscale="log", xlabel="hidden width H", title=act)
        ax.set_xticks(sorted(iso["hidden"].unique()),
                      [str(h) for h in sorted(iso["hidden"].unique())])
        ax.grid(True, which="both", alpha=0.3)
    axes[0][0].set_ylabel("e2e per pass (us); solid p50, dashed p99.9")
    if len(iso):
        axes[0][-1].legend(fontsize=7)
    fig.suptitle(title or "Isolation latency vs hidden width")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_inflation(t: pd.DataFrame, path: Path) -> None:
    t = t.assign(row=lambda d: d["hidden"].astype(str) + " " + d["kernel"] + " "
                 + d["activation"] + " " + d["placement"],
                 col=lambda d: d["rate_hz"].astype(str) + "Hz/" + d["body_us"].astype(str)
                 + "us/" + d["core"])
    order = list(dict.fromkeys(t.sort_values(["rate_hz", "body_us", "core"])["col"]))
    m = t.pivot_table(index="row", columns="col", values="inflation_p999",
                      aggfunc="first")[order]
    flagged = t.pivot_table(index="row", columns="col", values="isr_flag", aggfunc="first")[order]
    fig, ax = plt.subplots(figsize=(1.2 * m.shape[1] + 4, 0.3 * m.shape[0] + 2))
    vals = np.log10(m.to_numpy(float))
    im = ax.imshow(vals, aspect="auto", cmap="viridis")
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(m.shape[0]), m.index, fontsize=6)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.iat[i, j]
            if np.isfinite(v):
                fl = bool(flagged.reindex_like(m).iat[i, j])
                ax.text(j, i, f"{v:.1f}{'*' if fl else ''}", ha="center", va="center",
                        fontsize=6, color="white")
    fig.colorbar(im, label="log10 (p99.9 under disturbance / isolation p99.9)")
    ax.set_title("p99.9 inflation (* = ISR rate not achieved)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_speedup(sp: pd.DataFrame, path: Path) -> None:
    sp = sp.assign(x=lambda d: "H=" + d["hidden"].astype(str) + " " + d["activation"],
                   h=lambda d: d["kernel"] + " / " + d["placement"])
    xs = list(dict.fromkeys(sp["x"]))
    hs = sorted(sp["h"].unique())
    colors = _combo_colors(hs)
    w = 0.8 / max(1, len(hs))
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(xs) + 3), 4.2))
    for k, h in enumerate(hs):
        g = sp[sp["h"] == h].set_index("x")["speedup"]
        ax.bar([xs.index(x) + k * w for x in g.index], g.values, w, color=colors[h], label=h)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xticks([i + 0.4 - w / 2 for i in range(len(xs))], xs, rotation=45, ha="right",
                  fontsize=7)
    ax.set_ylabel("e2e p50 speedup vs f32-portable (x)")
    ax.legend(fontsize=7)
    ax.set_title("int8 speedup over float, isolation")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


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
        _plot_latency(s, plots / "latency_vs_h.png")
        L += ["![latency vs H](plots/latency_vs_h.png)", ""]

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
        _plot_inflation(infl, plots / "inflation_heatmap.png")
        L += ["![inflation heatmap](plots/inflation_heatmap.png)", ""]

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
        _plot_speedup(sp, plots / "speedup.png")
        L += ["![speedup](plots/speedup.png)", ""]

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
    kernels = sorted(iso["kernel"].unique())
    acts = sorted(iso["activation"].unique())
    colors = _combo_colors(sorted(iso["series"].unique()))
    fig, axes = plt.subplots(len(kernels), len(acts), squeeze=False, sharey=True,
                             figsize=(4.2 * len(acts), 3.4 * len(kernels)))
    for i, k in enumerate(kernels):
        for j, a in enumerate(acts):
            ax = axes[i][j]
            for ser, g in iso[(iso["kernel"] == k) & (iso["activation"] == a)].groupby("series"):
                g = g.sort_values("hidden")
                ax.plot(g["hidden"], g["p50_us"], "o-", color=colors[ser], label=ser)
                ax.plot(g["hidden"], g["p999_us"], "s--", color=colors[ser], alpha=0.6, ms=3)
            ax.set(xscale="log", yscale="log", title=f"{k} {a}")
            ax.grid(True, which="both", alpha=0.3)
            if j == 0:
                ax.set_ylabel("e2e us (solid p50, dashed p99.9)")
            if i == len(kernels) - 1:
                ax.set_xlabel("hidden width H")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=110)
    plt.close(fig)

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
