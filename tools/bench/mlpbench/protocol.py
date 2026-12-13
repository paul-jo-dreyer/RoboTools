"""Wire protocol: command formatting and strict reply parsing (no I/O here).

Every parser takes the reply lines of one command, terminator included, and
raises `ProtocolError` on anything that is not exactly the documented shape.
A RUN whose S-line count differs from `samples`, or that lacks DONE or OK, is
rejected as a whole: the caller retries it, so partial data is never kept.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .config import BenchConfig, RunConfig


class ProtocolError(Exception):
    """A reply was malformed, incomplete or timed out (retryable)."""


class DeviceError(Exception):
    """The device answered ERR (a host or firmware bug; not retryable)."""


INFO_KEYS = ("board", "chip", "cpu_hz", "overhead_cycles", "fixture_hash", "compiler", "flags")


@dataclass(frozen=True)
class DeviceInfo:
    board: str
    chip: str
    cpu_hz: int
    overhead_cycles: int
    fixture_hash: str
    compiler: str
    flags: str
    extra: dict[str, str] = field(default_factory=dict)  # R10: unknown keys, kept for meta


@dataclass(frozen=True)
class RunResult:
    status: str                       # "ok" | "nofit" | "unsupported"
    e2e: np.ndarray                   # uint32 cycles, pass order
    kern: np.ndarray
    fires: int = 0
    duration_cycles: int = 0
    nofit: tuple[int, int] | None = None   # (bytes_needed, capacity)
    reason: str | None = None


def format_run(rc: RunConfig, cfg: BenchConfig | None = None, *, samples: int | None = None,
               batch: int | None = None, warmup: int | None = None) -> str:
    samples = cfg.samples if samples is None else samples
    batch = cfg.batch if batch is None else batch
    warmup = cfg.warmup if warmup is None else warmup
    return (f"RUN {rc.hidden} {rc.kernel} {rc.activation} {rc.placement} {rc.rate_hz} "
            f"{rc.body_us} {rc.core} {samples} {batch} {warmup}")


def format_check(hidden: int, kernel: str, activation: str) -> str:
    return f"CHECK {hidden} {kernel} {activation}"


def _terminated(lines: list[str]) -> list[str]:
    """Body of a reply; raises unless it ends with OK. ERR raises DeviceError."""
    if not lines:
        raise ProtocolError("empty reply")
    last = lines[-1]
    if last.startswith("ERR"):
        raise DeviceError(last)
    if last != "OK":
        raise ProtocolError(f"reply does not end with OK: {last!r}")
    return lines[:-1]


_KV = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(\S*)$")


def parse_info_line(line: str) -> DeviceInfo:
    tok = line.split()
    if not tok or tok[0] != "INFO":
        raise ProtocolError(f"not an INFO line: {line!r}")
    kv: dict[str, str] = {}
    for t in tok[1:]:
        m = _KV.match(t)
        if not m:
            raise ProtocolError(f"bad INFO field {t!r}")
        kv[m.group(1)] = m.group(2)
    missing = [k for k in INFO_KEYS if k not in kv]
    if missing:
        raise ProtocolError(f"INFO missing {missing}")
    if not re.fullmatch(r"[0-9a-f]{8}", kv["fixture_hash"]):
        raise ProtocolError(f"bad fixture_hash {kv['fixture_hash']!r}")
    try:
        cpu_hz, overhead = int(kv["cpu_hz"]), int(kv["overhead_cycles"])
    except ValueError as e:
        raise ProtocolError(str(e)) from None
    return DeviceInfo(board=kv["board"], chip=kv["chip"], cpu_hz=cpu_hz,
                      overhead_cycles=overhead, fixture_hash=kv["fixture_hash"],
                      compiler=kv["compiler"], flags=kv["flags"],
                      extra={k: v for k, v in kv.items() if k not in INFO_KEYS})


def parse_hello(lines: list[str]) -> DeviceInfo:
    """INFO + OK. Lines before the INFO (boot noise) are ignored."""
    body = _terminated(lines)
    infos = [l for l in body if l.startswith("INFO ")]
    if not infos:
        raise ProtocolError("no INFO line")
    return parse_info_line(infos[-1])


def parse_check(lines: list[str], n_out: int, n_check: int = 16) -> np.ndarray:
    body = _terminated(lines)
    if len(body) != n_check:
        raise ProtocolError(f"CHECK: {len(body)} Y lines, expected {n_check}")
    out = np.empty((n_check, n_out), dtype=np.float32)
    for i, line in enumerate(body):
        tok = line.split()
        if len(tok) != n_out + 2 or tok[0] != "Y" or tok[1] != str(i):
            raise ProtocolError(f"CHECK: bad line {line!r}")
        try:
            out[i] = [np.float32(float(t)) for t in tok[2:]]
        except ValueError:
            raise ProtocolError(f"CHECK: bad number in {line!r}") from None
    return out


def _u(s: str, line: str, bits: int = 32) -> int:
    if not s.isdigit() or not s.isascii():
        raise ProtocolError(f"bad integer in {line!r}")
    v = int(s)
    if v >= 1 << bits:
        raise ProtocolError(f"integer out of range in {line!r}")
    return v


def parse_run(lines: list[str], samples: int, batch: int) -> RunResult:
    body = _terminated(lines)
    empty = np.zeros(0, dtype=np.uint32)
    if body and body[0].startswith("NOFIT"):
        tok = body[0].split()
        if len(body) != 1 or len(tok) != 3:
            raise ProtocolError(f"bad NOFIT reply {body!r}")
        return RunResult("nofit", empty, empty,
                         nofit=(_u(tok[1], body[0], 64), _u(tok[2], body[0], 64)))
    if body and body[0].startswith("UNSUPPORTED"):
        if len(body) != 1:
            raise ProtocolError(f"bad UNSUPPORTED reply {body!r}")
        return RunResult("unsupported", empty, empty, reason=body[0][len("UNSUPPORTED"):].strip())

    e2e = np.empty(samples, dtype=np.uint32)
    kern = np.empty(samples, dtype=np.uint32)
    i = 0      # line index
    done = 0   # samples parsed
    b = 0
    while done < samples:
        n = min(batch, samples - done)
        if i >= len(body) or body[i] != f"B {b}":
            got = body[i] if i < len(body) else "<end>"
            raise ProtocolError(f"expected 'B {b}', got {got!r} after {done}/{samples} samples")
        i += 1
        for _ in range(n):
            if i >= len(body):
                raise ProtocolError(f"reply ends after {done}/{samples} samples")
            tok = body[i].split()
            if len(tok) != 3 or tok[0] != "S":
                raise ProtocolError(f"expected S line in batch {b}, got {body[i]!r}"
                                    f" after {done}/{samples} samples")
            e2e[done] = _u(tok[1], body[i])
            kern[done] = _u(tok[2], body[i])
            done += 1
            i += 1
        b += 1
    if i != len(body) - 1:
        extra = body[i] if i < len(body) else "<end>"
        raise ProtocolError(f"expected DONE after {samples} samples, got {extra!r}")
    m = re.fullmatch(r"DONE fires=(\d+) duration_cycles=(\d+)", body[i])
    if not m:
        raise ProtocolError(f"bad DONE line {body[i]!r}")
    return RunResult("ok", e2e, kern, fires=int(m.group(1)), duration_cycles=int(m.group(2)))
