"""Sampler for measured MLP forward-pass latency (numpy + stdlib only).

Load a latency_model.json written by `mlpbench report`, pick a configuration, and draw per-step
compute delays in microseconds by inverse-CDF interpolation of the stored quantiles.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
KEY_FIELDS = ("hidden", "kernel", "activation", "placement", "rate_hz", "body_us", "core")
ISOLATION = {"rate_hz": 0, "body_us": 0, "core": "same"}


class LatencySampler:
    def __init__(self, levels, quantiles_us, key: dict, n: int = 0, flagged: bool = False):
        self.levels = np.asarray(levels, dtype=float)
        self.quantiles_us = np.asarray(quantiles_us, dtype=float)
        self.key, self.n, self.flagged = dict(key), n, flagged

    def sample(self, rng: np.random.Generator, size=None):
        """Draw latencies in us: u ~ U(0, 100), np.interp(u, levels, quantiles)."""
        u = rng.uniform(0.0, 100.0, size)
        out = np.interp(u, self.levels, self.quantiles_us)
        return float(out) if size is None else out


class LatencyModel:
    def __init__(self, data: dict):
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported latency model schema_version "
                             f"{data.get('schema_version')!r}, expected {SCHEMA_VERSION}")
        self.data = data
        self.levels = data["quantile_levels"]
        self._configs = {tuple(c[k] for k in KEY_FIELDS): c for c in data["configs"]}

    @classmethod
    def load(cls, path) -> "LatencyModel":
        return cls(json.loads(Path(path).read_text()))

    def keys(self) -> list[dict]:
        return [dict(zip(KEY_FIELDS, k)) for k in self._configs]

    def sampler(self, **key) -> LatencySampler:
        """Disturbance fields default to isolation (rate_hz=0, body_us=0, core='same')."""
        unknown = set(key) - set(KEY_FIELDS)
        if unknown:
            raise TypeError(f"unknown key fields: {sorted(unknown)}")
        full = {**ISOLATION, **key}
        missing = [k for k in KEY_FIELDS if k not in full]
        if missing:
            raise TypeError(f"missing key fields: {missing}")
        tup = tuple(full[k] for k in KEY_FIELDS)
        c = self._configs.get(tup)
        if c is None:
            near = sorted(self._configs, key=lambda t: sum(a != b for a, b in zip(t, tup)))[:5]
            lines = "; ".join("(" + ", ".join(f"{k}={v}" for k, v in zip(KEY_FIELDS, t)) + ")"
                              for t in near)
            raise KeyError(f"no latency config for "
                           f"{', '.join(f'{k}={v}' for k, v in zip(KEY_FIELDS, tup))}; "
                           f"closest available: {lines}")
        return LatencySampler(self.levels, c["quantiles_us"], dict(zip(KEY_FIELDS, tup)),
                              c.get("n", 0), c.get("flagged", False))
