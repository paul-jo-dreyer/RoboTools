"""Benchmark configuration loading and run-matrix expansion."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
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
class Profile:
    """A named sweep subset (bench.toml `[profiles.<name>]`); None = no override."""
    name: str
    hidden: list[int] | None = None
    rates_hz: list[int] | None = None
    disturbances: list[tuple[int, int, str]] | None = None
    samples: int | None = None
    max_seconds_per_config: float | None = None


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
    max_seconds_per_config: float = 60.0
    min_samples: int = 1000
    profiles: dict[str, Profile] = field(default_factory=dict)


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
    profiles = {
        name: Profile(
            name=name,
            hidden=list(p["hidden"]) if "hidden" in p else None,
            rates_hz=list(p["rates_hz"]) if "rates_hz" in p else None,
            disturbances=([(int(r), int(b), str(c)) for r, b, c in p["disturbances"]]
                          if "disturbances" in p else None),
            samples=p.get("samples"),
            max_seconds_per_config=p.get("max_seconds_per_config"),
        )
        for name, p in d.get("profiles", {}).items()
    }
    return BenchConfig(
        n_in=net["in"], n_out=net["out"], hidden=list(net["hidden"]),
        activations=list(net["activations"]), seed=net["seed"],
        n_inputs=meas["n_inputs"], n_check=meas["n_check"],
        warmup=meas["warmup"], batch=meas["batch"], samples=meas["samples"],
        rates_hz=list(dist["rates_hz"]), body_us=list(dist["body_us"]),
        max_duty=dist["max_duty"], per_channel=d["quant"]["per_channel"],
        headroom=d["report"]["headroom"], boards=boards,
        max_seconds_per_config=float(meas.get("max_seconds_per_config", 60.0)),
        min_samples=int(meas.get("min_samples", 1000)),
        profiles=profiles,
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


def expand_profile(cfg: BenchConfig, board: str, profile: str | None = None,
                   only_isolation: bool = False) -> list[RunConfig]:
    """The sweep's run list: the full matrix or a profile's subset, isolation first (R13).

    Within each group the order of `expand_matrix` is kept, so all nets run in
    isolation before any disturbance run and a partial sweep is still useful.
    `only_isolation` (R16) keeps only the rate_hz=0, body_us=0 runs; it composes
    with any profile.
    """
    runs = expand_matrix(cfg, board)
    if profile is not None:
        if profile not in cfg.profiles:
            raise KeyError(f"no [profiles.{profile}] in config")
        p = cfg.profiles[profile]
        if p.hidden is not None:
            runs = [r for r in runs if r.hidden in p.hidden]
        if p.rates_hz is not None:
            runs = [r for r in runs if r.rate_hz in p.rates_hz]
        if p.disturbances is not None:
            b = cfg.boards[board]
            dists = [(r, bu, c) for r, bu, c in p.disturbances
                     if c in b.cores and r * bu * 1e-6 <= cfg.max_duty]
            iso = [r for r in runs if r.rate_hz == 0]
            runs = iso + [RunConfig(r.board, r.hidden, r.kernel, r.activation, r.placement,
                                    rate, body, core)
                          for r in iso for (rate, body, core) in dists]
    iso = [r for r in runs if r.rate_hz == 0 and r.body_us == 0]
    if only_isolation:  # R16
        return iso
    return iso + [r for r in runs if not (r.rate_hz == 0 and r.body_us == 0)]
