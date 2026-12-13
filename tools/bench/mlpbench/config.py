"""Benchmark configuration loading and run-matrix expansion."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BoardConfig:
    name: str
    env: str
    baud: int
    kernels: list[str]
    placements: list[str]
    cores: list[str]


@dataclass(frozen=True)
class BenchConfig:
    n_in: int
    n_out: int
    hidden: list[int]
    activations: list[str]
    seed: int
    n_inputs: int
    n_check: int
    warmup: int
    batch: int
    samples: int
    rates_hz: list[int]
    body_us: list[int]
    max_duty: float
    per_channel: bool
    headroom: float
    boards: dict[str, BoardConfig]


@dataclass(frozen=True)
class RunConfig:
    board: str
    hidden: int
    kernel: str
    activation: str
    placement: str
    rate_hz: int
    body_us: int
    core: str

    def key(self) -> tuple:
        return (self.board, self.hidden, self.kernel, self.activation,
                self.placement, self.rate_hz, self.body_us, self.core)


def load_config(path: Path) -> BenchConfig:
    with open(path, "rb") as f:
        d = tomllib.load(f)
    net, meas, dist = d["network"], d["measure"], d["disturbance"]
    boards = {
        name: BoardConfig(name=name, env=b["env"], baud=b["baud"],
                          kernels=list(b["kernels"]),
                          placements=list(b["placements"]),
                          cores=list(b["cores"]))
        for name, b in d["boards"].items()
    }
    return BenchConfig(
        n_in=net["in"], n_out=net["out"], hidden=list(net["hidden"]),
        activations=list(net["activations"]), seed=net["seed"],
        n_inputs=meas["n_inputs"], n_check=meas["n_check"],
        warmup=meas["warmup"], batch=meas["batch"], samples=meas["samples"],
        rates_hz=list(dist["rates_hz"]), body_us=list(dist["body_us"]),
        max_duty=dist["max_duty"], per_channel=d["quant"]["per_channel"],
        headroom=d["report"]["headroom"], boards=boards,
    )


def expand_matrix(cfg: BenchConfig, board: str) -> list[RunConfig]:
    b = cfg.boards[board]
    dists = [(0, 0, "same")]
    for rate in cfg.rates_hz:
        for body in cfg.body_us:
            if rate * body * 1e-6 > cfg.max_duty:
                continue
            for core in b.cores:
                dists.append((rate, body, core))
    return [
        RunConfig(board, h, k, a, p, r, bu, c)
        for h in cfg.hidden for a in cfg.activations
        for k in b.kernels for p in b.placements
        for (r, bu, c) in dists
    ]
