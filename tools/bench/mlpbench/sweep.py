"""`mlpbench sweep`: drive the firmware through the run matrix and write the raw dataset.

Output, one directory per sweep (`results/<board>/<run_id>/`):
    samples.csv   one row per timed pass (CSV_COLUMNS), appended once per finished config
    meta.json     device info, git, config snapshot, per-run counters, NOFIT/UNSUPPORTED,
                  accuracy, tool versions; rewritten atomically after every config

Resume: passing an existing directory skips every config already recorded in
meta.json (runs with all their rows in samples.csv, NOFIT, UNSUPPORTED). Rows of
a config that was written to the CSV but not yet recorded in meta (a crash in
between) are dropped and the config is run again, so the CSV never holds a
partial or duplicated config.
"""
from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from .config import BenchConfig, RunConfig, expand_profile
from .device import Device
from .emit import emit_all
from .netgen import make_inputs, make_net
from .protocol import DeviceError, ProtocolError, RunResult
from .quantize import error_stats, forward_i8, quantize_net
from .reference import forward_f32

REPO_ROOT = Path(__file__).resolve().parents[3]
FIRMWARE_DIR = REPO_ROOT / "firmware/mlp_bench"
HEADERS_DIR = REPO_ROOT / "test_data/mlp/generated"

CSV_COLUMNS = ["board", "hidden", "kernel", "activation", "placement", "rate_hz", "body_us",
               "core", "batch", "pass", "input_idx", "e2e_cycles", "e2e_us", "kern_cycles",
               "kern_us"]

# R13 probe: isolation, same net/placement; data discarded.
PROBE_SAMPLES, PROBE_BATCH, PROBE_WARMUP = 20, 20, 3
WARMUP_MAX_S = 0.25        # warmup passes are capped at this much time per config
F32_CHECK_RTOL = 1e-5
ISR_OVERHEAD_US = 4.0      # measured per-fire cost beyond body_us on the ESP32 (Task 9)
MAX_CONSECUTIVE_FAILURES = 3
MIN_LINE_TIMEOUT_S = 10.0  # floor of the per-line RUN timeout (R14)

NOTES = [
    "fires counts only ISR fires inside the timed spans; duration_cycles is the sum of those "
    "spans, so expected fires = rate_hz * duration_cycles / cpu_hz.",
    f"each disturbance ISR costs about {ISR_OVERHEAD_US:g} us beyond body_us on the ESP32 "
    "(timer dispatch, entry/exit).",
    "ESP32: the 1 kHz FreeRTOS tick interrupt runs on the bench core (core 1) in every run, "
    "including isolation.",
    "samples per config follow R13: clamp(floor(max_seconds_per_config / probe_p50), "
    "min_samples, samples), rounded down to a multiple of batch; the actual n is in runs[].",
    "e2e_us/kern_us = cycles / cpu_hz * 1e6.",
]


def _key(rc: RunConfig) -> tuple[str, ...]:
    return tuple(str(x) for x in rc.key())


def _rc_dict(rc: RunConfig) -> dict:
    return dataclasses.asdict(rc)


def _rc_from(d: dict) -> RunConfig:
    return RunConfig(**{f.name: d[f.name] for f in dataclasses.fields(RunConfig)})


def _fmt_s(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s" if s >= 3600 else \
        f"{s // 60}m{s % 60:02d}s"


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=False))
    os.replace(tmp, path)


# ------------------------------------------------------------------ environment

def find_pio() -> str:
    p = shutil.which("pio")
    if p:
        return p
    home = Path.home() / "bin/pio"
    if home.exists():
        return str(home)
    raise SystemExit("pio not found on PATH or in ~/bin")


def default_tool_info(env: str) -> dict:
    info: dict = {}
    try:
        pio = find_pio()
        info["pio_version"] = subprocess.run([pio, "--version"], capture_output=True,
                                             text=True, timeout=60).stdout.strip()
        out = subprocess.run([pio, "pkg", "list", "-e", env], cwd=FIRMWARE_DIR,
                             capture_output=True, text=True, timeout=120).stdout
        info["pkg_list"] = out
        info["platform"] = [l.strip() for l in out.splitlines() if l.startswith("Platform")]
        info["framework"] = [l.strip(" ├└─│") for l in out.splitlines() if "framework-" in l]
    except (OSError, subprocess.SubprocessError, SystemExit) as e:
        info["error"] = str(e)
    return info


def git_info(repo: Path = REPO_ROOT) -> dict:
    def g(*args):
        r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    status = g("status", "--porcelain")
    return {"commit": g("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def check_headers(cfg: BenchConfig, headers_dir: Path) -> str:
    """Fresh emit vs the committed headers; returns the local fixture hash."""
    with tempfile.TemporaryDirectory() as d:
        h = emit_all(cfg, Path(d))
        fresh = {p.name: p.read_bytes() for p in Path(d).glob("*.hpp")}
    committed = {p.name: p.read_bytes() for p in Path(headers_dir).glob("mlpb_*.hpp")}
    if fresh != committed:
        raise SystemExit(
            f"the headers in {headers_dir} differ from a fresh emit of the config "
            f"(fixture_hash {h}); run `mlpbench gen`, commit the headers, then re-run the "
            f"sweep with --flash")
    return h


def flash_firmware(env: str, port: str, log) -> None:
    cmd = [find_pio(), "run", "-e", env, "-t", "upload", "--upload-port", port]
    log(f"flashing: {' '.join(cmd)} (in {FIRMWARE_DIR})")
    r = subprocess.run(cmd, cwd=FIRMWARE_DIR)
    if r.returncode != 0:
        raise SystemExit(f"flashing failed (exit {r.returncode})")


# ------------------------------------------------------------------ accuracy

def check_nets(dev: Device, cfg: BenchConfig, nets: list[RunConfig], log) -> dict:
    """CHECK every (hidden, kernel, activation): f32 within F32_CHECK_RTOL of the float
    reference, int8 bit-exact with the host int8 reference. Aborts on any failure."""
    inputs = make_inputs(cfg)
    x = inputs[:cfg.n_check]
    accuracy, failures = {}, []
    for rc in nets:
        name = f"{rc.hidden}/{rc.kernel}/{rc.activation}"
        net = make_net(cfg, rc.hidden)
        y_ref = forward_f32(net, rc.activation, x).astype(np.float32)
        y_dev = dev.check(rc, cfg.n_out, cfg.n_check)
        if rc.kernel.startswith("i8"):
            q = quantize_net(net, rc.activation, inputs, cfg.per_channel)
            y_host = forward_i8(q, x)[0].astype(np.float32)
            exact = bool(np.array_equal(y_dev, y_host))
            if not exact:
                bad = np.argwhere(y_dev != y_host)
                i, j = bad[0]
                failures.append(f"{name}: not bit-exact at {len(bad)} values, first "
                                f"[{i},{j}] device {y_dev[i, j]!r} host {y_host[i, j]!r}")
            accuracy[name] = {"bitexact": exact, **error_stats(y_dev, y_ref)}
        else:
            rel = float(np.max(np.abs(y_dev.astype(np.float64) - y_ref)
                               / np.maximum(np.abs(y_ref.astype(np.float64)), 1.0)))
            if not rel <= F32_CHECK_RTOL:
                failures.append(f"{name}: f32 max error {rel:.3g} > {F32_CHECK_RTOL:g}")
            accuracy[name] = {"max_rel_err": rel}
    if failures:
        raise SystemExit("CHECK failed, nothing was run:\n  " + "\n  ".join(failures))
    log(f"CHECK ok for {len(nets)} nets")
    return accuracy


# ------------------------------------------------------------------ planning

def plan_samples(p50_s: float, budget_s: float, min_samples: int, cap: int,
                 batch: int) -> tuple[int, int]:
    """R13: (samples, batch) for a config whose probe median is p50_s."""
    n = math.floor(budget_s / p50_s) if p50_s > 0 else cap
    n = min(cap, max(min_samples, n))
    if n >= batch:
        n = n // batch * batch
    return n, min(batch, n)


def plan_warmup(p50_s: float, warmup: int, max_s: float = WARMUP_MAX_S) -> int:
    """Warmup passes: `warmup`, cut to fit `max_s` on slow nets, at least 1."""
    if p50_s <= 0:
        return warmup
    return max(1, min(warmup, math.floor(max_s / p50_s)))


def slowdown(rc: RunConfig) -> float:
    """Expected pass-time factor from a same-core disturbance (incl. ISR overhead)."""
    if rc.rate_hz == 0 or rc.core != "same":
        return 1.0
    duty = rc.rate_hz * (rc.body_us + ISR_OVERHEAD_US) * 1e-6
    return 1.0 / max(1.0 - duty, 0.2)


def estimate_seconds(rc: RunConfig, samples: int, p50_s: float, p50_cycles: float,
                     baud: int, warmup: int = 0) -> float:
    """Wall time of one RUN. Calibrated on the ESP32 quick sweep (Task 11): passes and
    the S-line transfer do not overlap (the device prints after each batch)."""
    line_bytes = 2 * (len(str(int(p50_cycles))) + 1) + 2
    return ((samples + warmup) * p50_s * slowdown(rc)      # warmup + timed passes
            + samples * line_bytes * 10 / baud             # S lines on the wire
            + 0.05)                                        # setup, round trip


# ------------------------------------------------------------------ dataset files

class Dataset:
    def __init__(self, out_dir: Path):
        self.dir = out_dir
        self.csv = out_dir / "samples.csv"
        self.meta_path = out_dir / "meta.json"

    def load_meta(self) -> dict | None:
        return json.loads(self.meta_path.read_text()) if self.meta_path.exists() else None

    def save_meta(self, meta: dict) -> None:
        _write_json_atomic(self.meta_path, meta)

    def reconcile(self, meta: dict) -> set[tuple[str, ...]]:
        """Keep only fully recorded configs in CSV and meta; return the done keys."""
        counts: dict[tuple, int] = {}
        if self.csv.exists():
            with open(self.csv, newline="") as f:
                r = csv.reader(f)
                next(r, None)
                for row in r:
                    k = tuple(row[:8])
                    counts[k] = counts.get(k, 0) + 1
        runs = [r for r in meta["runs"]
                if counts.get(_key(_rc_from(r)), 0) == r["samples"]]
        good = {_key(_rc_from(r)) for r in runs}
        if len(runs) != len(meta["runs"]) or set(counts) - good:
            self._rewrite_keeping(good)
        meta["runs"] = runs
        done = set(good)
        done |= {_key(_rc_from(r)) for r in meta["nofit"]}
        done |= {_key(_rc_from(r)) for r in meta["unsupported"]}
        return done

    def _rewrite_keeping(self, keep: set) -> None:
        if not self.csv.exists():
            return
        tmp = self.csv.with_suffix(".csv.tmp")
        with open(self.csv, newline="") as fin, open(tmp, "w", newline="") as fout:
            r, w = csv.reader(fin), csv.writer(fout, lineterminator="\n")
            w.writerow(next(r))
            for row in r:
                if tuple(row[:8]) in keep:
                    w.writerow(row)
        os.replace(tmp, self.csv)

    def append(self, rc: RunConfig, res: RunResult, batch: int, n_inputs: int,
               cpu_hz: int) -> None:
        new = not self.csv.exists()
        prefix = ",".join(_key(rc))
        scale = 1e6 / cpu_hz
        e2e, kern = res.e2e.tolist(), res.kern.tolist()
        lines = [f"{prefix},{p // batch},{p},{p % n_inputs},{e},{e * scale:.4f},"
                 f"{k},{k * scale:.4f}\n" for p, (e, k) in enumerate(zip(e2e, kern))]
        with open(self.csv, "a", newline="") as f:
            if new:
                f.write(",".join(CSV_COLUMNS) + "\n")
            f.writelines(lines)
            f.flush()
            os.fsync(f.fileno())


# ------------------------------------------------------------------ sweep

def sweep(cfg: BenchConfig, board: str, port: str, out_dir: Path | None, flash: bool,
          quick: bool, *, only_isolation: bool = False,
          device_factory: Callable[[str, int], Device] | None = None,
          headers_dir: Path = HEADERS_DIR, tool_info: Callable[[], dict] | None = None,
          log: Callable[..., None] | None = None) -> Path:
    log = log or (lambda *a: print(*a, flush=True))
    if board not in cfg.boards:
        raise SystemExit(f"unknown board {board!r}; config has {sorted(cfg.boards)}")
    bcfg = cfg.boards[board]
    profile = "quick" if quick else None
    prof = cfg.profiles.get(profile) if profile else None
    cap = (prof.samples if prof and prof.samples else None) or cfg.samples
    budget = (prof.max_seconds_per_config if prof and prof.max_seconds_per_config
              else None) or cfg.max_seconds_per_config
    runs = expand_profile(cfg, board, profile, only_isolation)

    # 1. local fixtures, 2. optional flash
    local_hash = check_headers(cfg, headers_dir)
    if flash:
        flash_firmware(bcfg.env, port, log)
    tools = (tool_info or (lambda: default_tool_info(bcfg.env)))()

    # output directory (new or resumed)
    if out_dir is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_dir = REPO_ROOT / "results" / board / run_id
    out_dir = Path(out_dir)
    ds = Dataset(out_dir)
    meta = ds.load_meta()
    resumed = meta is not None
    if resumed:
        for k, want in (("board", board), ("profile", profile),
                        ("only_isolation", only_isolation), ("fixture_hash", local_hash)):
            if meta.get(k) != want:
                raise SystemExit(f"cannot resume {out_dir}: {k} is {meta.get(k)!r} there, "
                                 f"{want!r} now")
    else:
        meta = {"run_id": out_dir.name, "board": board, "profile": profile,
                "only_isolation": only_isolation, "fixture_hash": local_hash,
                "status": "partial", "started_utc": datetime.now(timezone.utc).isoformat(),
                "finished_utc": None, "device": None, "sessions": [], "git": git_info(),
                "config": dataclasses.asdict(cfg),
                "budget": {"samples_cap": cap, "min_samples": cfg.min_samples,
                           "max_seconds_per_config": budget},
                "tools": tools, "notes": NOTES, "accuracy": {}, "probes": {},
                "runs": [], "nofit": [], "unsupported": [], "failed": []}
    done = ds.reconcile(meta)

    # 3. device + hash
    factory = device_factory or (lambda p, b: Device.open(p, b, log=log))
    dev = factory(port, bcfg.baud)
    session = {"started_utc": datetime.now(timezone.utc).isoformat(), "retries": 0,
               "nudges": 0, "skipped_lines": 0, "failures": 0}
    try:
        info = dev.info or dev.connect()
        if info.fixture_hash != local_hash:
            raise SystemExit(f"firmware fixture_hash {info.fixture_hash} != local {local_hash}; "
                             f"re-run with --flash")
        if info.board != board:
            raise SystemExit(f"device reports board={info.board}, sweep is for {board}")
        out_dir.mkdir(parents=True, exist_ok=True)
        meta["device"] = dataclasses.asdict(info)
        meta["sessions"].append(session)
        log(f"device: {info.board} {info.chip} {info.cpu_hz} Hz, fixture_hash {info.fixture_hash}"
            f", flags {info.flags} {info.extra}")

        # 4. CHECK every net in the sweep
        nets = list({(r.hidden, r.kernel, r.activation): r for r in runs}.values())
        meta["accuracy"].update(check_nets(dev, cfg, nets, log))
        ds.save_meta(meta)

        todo = [r for r in runs if _key(r) not in done]
        log(f"{len(runs)} configs ({profile or 'full'}"
            f"{', isolation only' if only_isolation else ''}), {len(runs) - len(todo)} "
            f"already done, {len(todo)} to run -> {out_dir}")
        _run_all(dev, cfg, info, todo, ds, meta, session, cap, budget, bcfg.baud, log)
        meta["status"] = "complete"
        meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    finally:
        session.update(nudges=dev.nudges, skipped_lines=dev.skipped_lines)
        if meta.get("sessions") and meta["sessions"][-1] is session:
            ds.save_meta(meta)
        dev.close()
    log(f"sweep {meta['status']}: {len(meta['runs'])} runs, {len(meta['nofit'])} NOFIT, "
        f"{len(meta['unsupported'])} UNSUPPORTED, {len(meta['failed'])} failed, "
        f"{session['retries']} retries, {dev.nudges} nudges -> {out_dir}")
    return out_dir


def _probe_all(dev: Device, todo: list[RunConfig], meta: dict, session: dict, log) -> dict:
    """R13 probe per (net, placement): isolation, discarded; reused for all variants."""
    probes: dict[tuple, dict] = {}
    for rc in todo:
        pk = (rc.hidden, rc.kernel, rc.activation, rc.placement)
        if pk in probes:
            continue
        iso = RunConfig(rc.board, rc.hidden, rc.kernel, rc.activation, rc.placement, 0, 0, "same")
        res = None
        for attempt in (1, 2):
            try:
                res = dev.run(iso, samples=PROBE_SAMPLES, batch=PROBE_BATCH,
                              warmup=PROBE_WARMUP, line_timeout=60.0, nudge_after=10.0)
                break
            except ProtocolError as e:
                session["retries"] += 1
                log(f"probe {pk}: {e}" + ("; retrying" if attempt == 1 else ""))
                _resync_or_exit(dev, 60.0, 10.0, None)
                if attempt == 2:
                    raise SystemExit(f"probe failed twice for {pk}: {e}")
        if res.status == "ok":
            e2e = res.e2e.astype(np.float64)
            p = {"status": "ok", "p50_cycles": float(np.median(e2e)),
                 "p99_cycles": float(np.percentile(e2e, 99))}
        else:
            p = {"status": res.status, "nofit": res.nofit, "reason": res.reason}
        probes[pk] = p
        meta["probes"]["/".join(map(str, pk))] = p
    return probes


def _run_all(dev: Device, cfg: BenchConfig, info, todo: list[RunConfig], ds: Dataset,
             meta: dict, session: dict, cap: int, budget: float, baud: int, log) -> None:
    hz = info.cpu_hz
    probes = _probe_all(dev, todo, meta, session, log)
    ds.save_meta(meta)

    def plan(rc):
        p = probes[(rc.hidden, rc.kernel, rc.activation, rc.placement)]
        if p["status"] != "ok":
            return None
        p50_s = p["p50_cycles"] / hz
        n, b = plan_samples(p50_s, budget, cfg.min_samples, cap, cfg.batch)
        w = plan_warmup(p50_s, cfg.warmup)
        return n, b, w, p, estimate_seconds(rc, n, p50_s, p["p50_cycles"], baud, w)

    plans = [plan(rc) for rc in todo]
    est_total = sum(p[4] for p in plans if p)
    log(f"estimate: {_fmt_s(est_total)} for {len(todo)} configs "
        f"({sum(p is None for p in plans)} skipped by probe NOFIT/UNSUPPORTED)")

    t0 = time.monotonic()
    est_done = 0.0
    consecutive_failures = 0
    for i, (rc, pl) in enumerate(zip(todo, plans), 1):
        desc = (f"H={rc.hidden} {rc.kernel} {rc.activation} {rc.placement} "
                f"rate={rc.rate_hz} body={rc.body_us} core={rc.core}")
        if pl is None:
            p = probes[(rc.hidden, rc.kernel, rc.activation, rc.placement)]
            _record_skip(meta, rc, p["status"], p.get("nofit"), p.get("reason"), log, desc)
            ds.save_meta(meta)
            continue
        n, batch, warmup, p, est = pl
        f = slowdown(rc)
        per_batch_s = max(batch, warmup) * p["p99_cycles"] / hz * f
        line_timeout = max(MIN_LINE_TIMEOUT_S, 3.0 * per_batch_s)
        nudge_after = max(dev.nudge_after_s, 1.5 * per_batch_s)
        res, attempts = None, 0
        for attempts in (1, 2):
            try:
                res = dev.run(rc, samples=n, batch=batch, warmup=warmup,
                              line_timeout=line_timeout, nudge_after=nudge_after)
                if res.status == "ok" and res.e2e.size and int(res.e2e.min()) == 0:
                    raise ProtocolError("a sample is 0 cycles (unwritten slot)")
                break
            except ProtocolError as e:
                res = None
                session["retries"] += 1
                log(f"[{i}/{len(todo)}] {desc}: {e}"
                    + ("; retrying" if attempts == 1 else "; giving up"))
                # The device may still be running this RUN: wait for its reply to end
                # before sending anything that expects a fresh reply.
                _resync_or_exit(dev, line_timeout, nudge_after, ds.dir)
            except DeviceError as e:
                raise SystemExit(f"device rejected RUN for {desc}: {e}") from None
        if res is None:
            consecutive_failures += 1
            session["failures"] += 1
            meta["failed"].append({**_rc_dict(rc), "samples": n})
            ds.save_meta(meta)
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                raise SystemExit(f"{consecutive_failures} configs failed in a row; aborting. "
                                 f"Resume with --resume {ds.dir}")
            continue
        consecutive_failures = 0
        if res.status != "ok":
            _record_skip(meta, rc, res.status, res.nofit, res.reason, log, desc)
        else:
            ds.append(rc, res, batch, cfg.n_inputs, hz)
            expected = rc.rate_hz * res.duration_cycles / hz
            meta["failed"] = [x for x in meta["failed"] if _key(_rc_from(x)) != _key(rc)]
            meta["runs"].append({
                **_rc_dict(rc), "samples": n, "batch": batch, "warmup": warmup,
                "fires": res.fires, "duration_cycles": res.duration_cycles,
                "expected_fires": expected,
                "fires_ratio": (res.fires / expected) if expected else None,
                "probe_p50_cycles": p["p50_cycles"], "attempts": attempts,
                "p50_cycles": float(np.median(res.e2e))})
        ds.save_meta(meta)
        est_done += est
        el = time.monotonic() - t0
        rate = el / est_done if est_done else 1.0
        eta = (est_total - est_done) * rate
        med = float(np.median(res.e2e)) / hz * 1e6 if res.status == "ok" else float("nan")
        log(f"[{i}/{len(todo)}] {desc} n={n} p50={med:.1f}us "
            f"elapsed {_fmt_s(el)} ETA {_fmt_s(eta)}")


def _resync_or_exit(dev: Device, line_timeout: float, hello_every: float,
                    out_dir: Path | None) -> None:
    try:
        dev.resync(line_timeout, hello_every)
    except ProtocolError as e:
        hint = f" Resume with --resume {out_dir}" if out_dir else ""
        raise SystemExit(f"device lost: {e}.{hint}") from None


def _record_skip(meta, rc, status, nofit, reason, log, desc) -> None:
    if status == "nofit":
        meta["nofit"].append({**_rc_dict(rc), "bytes_needed": nofit[0], "capacity": nofit[1]})
        log(f"NOFIT {desc}: needs {nofit[0]} B, capacity {nofit[1]} B")
    else:
        meta["unsupported"].append({**_rc_dict(rc), "reason": reason})
        log(f"UNSUPPORTED {desc}: {reason}")
