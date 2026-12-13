"""Export measured e2e latency distributions as a versioned JSON model (latency_model.json).

One entry per measured RunConfig, so NOFIT / UNSUPPORTED / failed configs (no samples) never
appear. Flagged configs (ISR rate not achieved) are kept and marked; configs with fewer than
LOW_N samples are kept and marked "low_n". Consumed by robotools.latency_model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .report import KEYS, P999_MIN_N, summarize

SCHEMA_VERSION = 1
QUANTILE_LEVELS = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9, 100]


def export_model(df: pd.DataFrame, meta: dict, out: Path) -> Path:
    dev = meta.get("device") or {}
    summ = summarize(df, meta, 0.5)  # headroom is irrelevant here; reuse n and isr_flag
    info = {tuple(str(r[k]) for k in KEYS): r for r in summ.to_dict("records")}
    configs = []
    if len(df):
        for key, g in df.groupby(KEYS, sort=True):
            d = dict(zip(KEYS, key))
            r = info[tuple(str(v) for v in key)]
            q = np.percentile(g["e2e_us"].to_numpy(float), QUANTILE_LEVELS)
            c = {"hidden": int(d["hidden"]), "kernel": d["kernel"],
                 "activation": d["activation"], "placement": d["placement"],
                 "rate_hz": int(d["rate_hz"]), "body_us": int(d["body_us"]),
                 "core": d["core"], "n": int(r["n"]), "flagged": bool(r["isr_flag"]),
                 "quantiles_us": [float(x) for x in q]}
            if c["n"] < P999_MIN_N:
                c["low_n"] = True
            configs.append(c)
    model = {"schema_version": SCHEMA_VERSION,
             "board": dev.get("board", meta.get("board")), "chip": dev.get("chip"),
             "cpu_hz": dev.get("cpu_hz"), "unit": "us",
             "quantile_levels": QUANTILE_LEVELS, "configs": configs}
    out = Path(out)
    out.write_text(json.dumps(model, indent=1) + "\n")
    return out
