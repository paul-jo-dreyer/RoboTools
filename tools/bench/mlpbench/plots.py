"""Report figures. One encoding everywhere: colour = kernel, marker/line style = placement.

Palette: slots 1-3 of the dataviz reference categorical theme (validated light mode,
CVD-adjacent ΔE ≥ 12.6). Orange and aqua sit below 3:1 contrast on white, so every
figure also carries a legend and the report repeats the numbers in tables.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
KERNEL_COLORS = {"f32-portable": "#257de0", "i8-portable": "#f47230", "i8-cmsisnn": "#00b894"}
_EXTRA = ["#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# fastest memory first; RAM-like regions share the solid style
PLACEMENT_STYLE = {
    "ram": ("o", "-"), "dtcm": ("o", "-"), "ocram": ("s", "--"), "flash": ("^", ":"),
}
PLACEMENT_ORDER = ["ram", "dtcm", "ocram", "flash"]
ACT_MARKERS = {"relu": "o", "gelu": "s", "sigmoid": "D", "tanh": "^"}
RATE_BANDS_HZ = [100, 500, 1000, 2000]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlecolor": TEXT, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6,
})


def kernel_color(kernel: str) -> str:
    """Fixed colour per kernel name; unknown kernels take the next slots in order."""
    if kernel not in KERNEL_COLORS:
        KERNEL_COLORS[kernel] = _EXTRA[(len(KERNEL_COLORS) - 3) % len(_EXTRA)]
    return KERNEL_COLORS[kernel]


def _style(placement: str) -> tuple[str, str]:
    return PLACEMENT_STYLE.get(placement, ("v", "-."))


def _porder(placements) -> list[str]:
    return sorted(set(placements), key=lambda p: (PLACEMENT_ORDER.index(p)
                                                 if p in PLACEMENT_ORDER else 99, p))


def _net_label(h: int) -> str:
    return f"2×{h}"


def _grid(ax, axis="y") -> None:
    ax.grid(True, axis=axis, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_latency(iso: pd.DataFrame, path: Path, title: str) -> None:
    """Isolation p50 per pass vs network width, one panel per activation.
    Marker = p50; whisker up to p99.9."""
    acts = sorted(iso["activation"].unique())
    hs = sorted(iso["hidden"].unique())
    fig, axes = plt.subplots(1, max(1, len(acts)), figsize=(3.1 * max(1, len(acts)), 3.6),
                             squeeze=False, sharey=True)
    combos = [(k, p) for k in sorted(iso["kernel"].unique()) for p in _porder(iso["placement"])]
    n = max(1, len(combos))
    for ax, act in zip(axes[0], acts):
        a = iso[iso["activation"] == act]
        for i, (k, p) in enumerate(combos):
            g = a[(a["kernel"] == k) & (a["placement"] == p)].sort_values("hidden")
            if g.empty:
                continue
            x = np.array([hs.index(h) for h in g["hidden"]]) + (i - (n - 1) / 2) * 0.06
            m, ls = _style(p)
            y, top = g["p50_us"].to_numpy(), g["p999_us"].to_numpy()
            ax.errorbar(x, y, yerr=[np.zeros_like(y), np.maximum(top - y, 0)], fmt=m, ls=ls,
                        color=kernel_color(k), lw=1.5, ms=6, capsize=2, elinewidth=1,
                        label=f"{k}, {p}")
        ax.set_yscale("log")
        ax.set_xticks(range(len(hs)), [_net_label(h) for h in hs])
        ax.set_xlim(-0.4, len(hs) - 0.6)
        ax.set_title(act)
        ax.set_xlabel("network")
        _grid(ax)
    axes[0][0].set_ylabel("time per pass (µs, log)\nmarker p50, whisker to p99.9")
    h, l = axes[0][0].get_legend_handles_labels()
    for ax in axes[0][1:]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=min(4, len(l)), bbox_to_anchor=(0.5, -0.08),
               fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    _save(fig, path)


def plot_inflation(t: pd.DataFrame, path: Path) -> None:
    """Slowdown of p99.9 vs isolation, one column per disturbance setting; each dot is one
    net/kernel/activation/placement. A cross marks a run whose ISR rate fell short."""
    t = t.copy()
    t["setting"] = (t["rate_hz"] // 1000).astype(str) + " kHz × " + t["body_us"].astype(str) \
        + " µs\n" + t["core"] + " core"
    order = list(dict.fromkeys(t.sort_values(["core", "rate_hz", "body_us"],
                                             key=lambda c: c.map({"other": 0, "same": 1})
                                             if c.name == "core" else c)["setting"]))
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(1.9 * max(1, len(order)) + 1.6, 3.6))
    seen = set()
    for j, s in enumerate(order):
        g = t[t["setting"] == s]
        for _, r in g.iterrows():
            m, _ = _style(r["placement"])
            lab = f"{r['kernel']}, {r['placement']}"
            ax.scatter(j + rng.uniform(-0.22, 0.22), r["inflation_p999"], s=22, marker=m,
                       color=kernel_color(r["kernel"]), edgecolor="white", lw=0.6,
                       label=None if lab in seen else lab, zorder=3)
            seen.add(lab)
            if r.get("isr_flag"):
                ax.scatter(j, r["inflation_p999"], marker="x", color=TEXT, s=30, zorder=4)
        med = float(np.nanmedian(g["inflation_p999"]))
        ax.hlines(med, j - 0.32, j + 0.32, color=TEXT, lw=1.2, zorder=2)
        ax.annotate(f"median {med:.2f}×", (j + 0.34, med), va="center", fontsize=8,
                    color=TEXT)
    ax.axhline(1, color=TEXT2, lw=0.8, ls="--", zorder=1)
    ax.set_xticks(range(len(order)), order)
    ax.set_xlim(-0.5, len(order) - 0.1)
    ax.set_ylabel("p99.9 under interrupts ÷ isolation p99.9")
    ax.set_title("Slowdown from a periodic interrupt (each dot = one network setup)",
                 loc="left", fontsize=11)
    _grid(ax)
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    if t["isr_flag"].fillna(False).any():
        ax.text(0.99, 0.02, "× = interrupt rate not reached", transform=ax.transAxes,
                ha="right", fontsize=7, color=TEXT2)
    fig.tight_layout()
    _save(fig, path)


def int8_vs_best_float(iso: pd.DataFrame) -> pd.DataFrame:
    """Per int8 setup: fastest float32 p50 for the same net (any placement that fits)
    ÷ int8 p50. > 1 means int8 is faster than the best float option."""
    f32 = iso[iso["kernel"].str.startswith("f32")]
    best = f32.loc[f32.groupby(["hidden", "activation"])["p50_us"].idxmin(),
                   ["hidden", "activation", "placement", "p50_us"]].rename(
        columns={"placement": "f32_placement", "p50_us": "f32_best_p50_us"})
    i8 = iso[~iso["kernel"].str.startswith("f32")]
    out = i8.merge(best, on=["hidden", "activation"], how="inner")
    out["ratio"] = out["f32_best_p50_us"] / out["p50_us"]
    return out


def plot_int8_vs_float(iso: pd.DataFrame, path: Path) -> None:
    d = int8_vs_best_float(iso)
    if d.empty:
        return
    rows = [(h, a) for h in sorted(d["hidden"].unique())
            for a in sorted(d["activation"].unique())]
    fig, ax = plt.subplots(figsize=(6.4, max(2.8, 0.28 * len(rows) + 1.6)))
    seen = set()
    for (k, p), g in d.groupby(["kernel", "placement"]):
        m, _ = _style(p)
        ys = [rows.index((h, a)) for h, a in zip(g["hidden"], g["activation"])]
        lab = f"{k}, {p}"
        ax.scatter(g["ratio"], ys, marker=m, s=34, color=kernel_color(k), edgecolor="white",
                   lw=0.6, label=None if lab in seen else lab, zorder=3)
        seen.add(lab)
    ax.axvline(1, color=TEXT, lw=1)
    ax.set_xscale("log")
    lo, hi = d["ratio"].min(), d["ratio"].max()
    ax.set_xlim(min(lo, 1) / 1.3, max(hi, 1) * 1.3)
    ax.set_yticks(range(len(rows)), [f"{_net_label(h)} {a}" for h, a in rows], fontsize=8)
    ax.invert_yaxis()
    ticks = [t for t in (0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20, 30)
             if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
    ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    tr = ax.get_xaxis_transform()
    ax.text(1.04, 1.005, "int8 faster →", fontsize=8, color=TEXT2, va="bottom", transform=tr)
    ax.text(0.96, 1.005, "← float32 faster", fontsize=8, color=TEXT2, ha="right",
            va="bottom", transform=tr)
    ax.set_xlabel("fastest float32 p50 ÷ int8 p50 (log)")
    ax.set_title("int8 vs the fastest float32 setup that fits, isolation", loc="left",
                 fontsize=11, pad=18)
    _grid(ax, "x")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    _save(fig, path)


def plot_safe_rate(iso: pd.DataFrame, nofit: list[dict], path: Path, headroom: float,
                   title: str) -> None:
    """Max safe loop rate (headroom / isolation p99.9) per setup; marker per activation,
    line spans the activation range. Shaded bands mark common loop rates."""
    setups = sorted({(int(r["hidden"]), r["kernel"], r["placement"]) for _, r in iso.iterrows()}
                    | {(int(n["hidden"]), n["kernel"], n["placement"]) for n in nofit},
                    key=lambda s: (s[0], s[1], PLACEMENT_ORDER.index(s[2])
                                   if s[2] in PLACEMENT_ORDER else 99))
    if not setups:
        return
    fig, ax = plt.subplots(figsize=(7.2, max(2.8, 0.3 * len(setups) + 1.8)))
    rates = iso["max_safe_hz"].replace([np.inf, -np.inf], np.nan).dropna()
    lo = min([RATE_BANDS_HZ[0]] + list(rates)) / 2
    hi = max([RATE_BANDS_HZ[-1]] + list(rates)) * 2
    for i, b in enumerate(RATE_BANDS_HZ):
        ax.axvline(b, color=TEXT2, lw=0.8, ls=":", zorder=1)
        ax.text(b, 1.005, f"{b:g} Hz" if b < 1000 else f"{b / 1000:g} kHz", ha="center",
                va="bottom", fontsize=8, color=TEXT2, transform=ax.get_xaxis_transform())
    acts_seen = set()
    for y, (h, k, p) in enumerate(setups):
        g = iso[(iso["hidden"] == h) & (iso["kernel"] == k) & (iso["placement"] == p)]
        c = kernel_color(k)
        if g.empty:
            ax.text(lo * 1.1, y, "does not fit", va="center", fontsize=8, color=TEXT2,
                    style="italic")
            continue
        v = g["max_safe_hz"].to_numpy(float)
        ax.hlines(y, v.min(), v.max(), color=c, lw=2, zorder=2)
        for _, r in g.iterrows():
            a = r["activation"]
            ax.scatter(r["max_safe_hz"], y, marker=ACT_MARKERS.get(a, "v"), s=30,
                       facecolor=c, edgecolor="white", lw=0.6, zorder=3)
            acts_seen.add(a)
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [t for t in (5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000)
             if lo <= t <= hi]
    ax.set_xticks(ticks, [f"{t:g}" if t < 1000 else f"{t / 1000:g}k" for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks(range(len(setups)), [f"{_net_label(h)}  {k}  {p}" for h, k, p in setups],
                  fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"max safe loop rate (Hz, log) = {headroom:g} ÷ isolation p99.9")
    ax.set_title(title, loc="left", fontsize=11, pad=18)
    _grid(ax, "x")
    handles = [plt.Line2D([], [], color=kernel_color(k), lw=2, label=k)
               for k in sorted({s[1] for s in setups})]
    handles += [plt.Line2D([], [], ls="", marker=ACT_MARKERS.get(a, "v"), color=TEXT2,
                           label=a) for a in sorted(acts_seen)]
    ax.legend(handles=handles, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    _save(fig, path)


def plot_comparison(iso: pd.DataFrame, path: Path) -> None:
    """Isolation p50 (median over activations) per board, one panel per kernel.
    Colour = kernel, marker = placement, line style + filled/hollow marker = board."""
    boards = sorted(iso["board"].unique())
    kernels = sorted(iso["kernel"].unique())
    hs = sorted(iso["hidden"].unique())
    fig, axes = plt.subplots(1, len(kernels), figsize=(3.4 * len(kernels), 3.6),
                             squeeze=False, sharey=True)
    board_ls = ["-", "--", ":", "-."]
    for ax, k in zip(axes[0], kernels):
        for bi, b in enumerate(boards):
            g0 = iso[(iso["board"] == b) & (iso["kernel"] == k)]
            for p in _porder(g0["placement"]):
                g = g0[g0["placement"] == p].groupby("hidden")["p50_us"].median()
                m, _ = _style(p)
                ax.plot([hs.index(h) for h in g.index], g.values, marker=m,
                        ls=board_ls[bi % 4], color=kernel_color(k), lw=1.5,
                        mfc="white" if bi else kernel_color(k), label=f"{b}, {p}")
        ax.set_yscale("log")
        ax.set_xticks(range(len(hs)), [_net_label(h) for h in hs])
        ax.set_title(k)
        _grid(ax)
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("p50 per pass (µs, log)\nmedian over activations")
    fig.suptitle("Board comparison, isolation", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    _save(fig, path)
