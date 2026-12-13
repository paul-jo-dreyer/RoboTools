from pathlib import Path

import numpy as np
import pytest

from mlpbench.config import RunConfig, load_config
from mlpbench.device import Device
from mlpbench.protocol import (ProtocolError, format_run, parse_check, parse_hello,
                               parse_run)

CFG = Path(__file__).resolve().parents[1] / "bench.toml"

INFO = ("INFO board=esp32 chip=ESP32-D0WD-V3_rev3.1 cpu_hz=240000000 overhead_cycles=1 "
        "fixture_hash=0ae44000 compiler=gcc-14.2.0 "
        "flags=-O2,__cplusplus=202002,fast_code=iram,libm=flash ram_cap=150000")


def test_format_run_isolation():
    cfg = load_config(CFG)
    rc = RunConfig("esp32", 64, "f32-portable", "relu", "ram", 0, 0, "same")
    assert format_run(rc, cfg) == "RUN 64 f32-portable relu ram 0 0 same 10000 1000 50"


def test_format_run_overrides():
    cfg = load_config(CFG)
    rc = RunConfig("esp32", 256, "i8-portable", "gelu", "flash", 10000, 5, "other")
    assert (format_run(rc, cfg, samples=2000, batch=500, warmup=10)
            == "RUN 256 i8-portable gelu flash 10000 5 other 2000 500 10")


def test_parse_hello_keeps_extra_keys():
    info = parse_hello(["garbage �", INFO, "OK"])
    assert info.board == "esp32" and info.cpu_hz == 240_000_000
    assert info.fixture_hash == "0ae44000" and info.overhead_cycles == 1
    assert info.flags.startswith("-O2,")
    assert info.extra == {"ram_cap": "150000"}


def test_parse_hello_requires_ok_and_keys():
    with pytest.raises(ProtocolError):
        parse_hello([INFO])
    with pytest.raises(ProtocolError):
        parse_hello(["INFO board=esp32 chip=x", "OK"])


def _run_lines(batches, per_batch, fires=7, dur=123456789012):
    lines, v = [], 100
    for b in range(batches):
        lines.append(f"B {b}")
        for _ in range(per_batch):
            lines.append(f"S {v} {v - 10}")
            v += 1
    return lines + [f"DONE fires={fires} duration_cycles={dur}", "OK"]


def test_parse_run_ok():
    r = parse_run(_run_lines(2, 3), samples=6, batch=3)
    assert r.status == "ok"
    assert len(r.e2e) == 6 and len(r.kern) == 6
    assert r.e2e.dtype == np.uint32
    assert list(r.e2e) == [100, 101, 102, 103, 104, 105]
    assert list(r.kern) == [90, 91, 92, 93, 94, 95]
    assert r.fires == 7 and r.duration_cycles == 123456789012
    assert r.nofit is None and r.reason is None


def test_parse_run_short_last_batch():
    lines = ["B 0", "S 1 1", "S 2 2", "B 1", "S 3 3", "DONE fires=0 duration_cycles=6", "OK"]
    r = parse_run(lines, samples=3, batch=2)
    assert list(r.e2e) == [1, 2, 3]


def test_parse_run_rejects_short_batch():
    lines = _run_lines(1, 5)  # 5 S lines, samples=6
    with pytest.raises(ProtocolError):
        parse_run(lines, samples=6, batch=6)


def test_parse_run_rejects_long_batch():
    lines = _run_lines(2, 3)
    lines.insert(3, "S 1 1")
    with pytest.raises(ProtocolError):
        parse_run(lines, samples=6, batch=3)


def test_parse_run_rejects_missing_done():
    lines = _run_lines(2, 3)
    lines = [l for l in lines if not l.startswith("DONE")]
    with pytest.raises(ProtocolError):
        parse_run(lines, samples=6, batch=3)


def test_parse_run_rejects_missing_ok():
    with pytest.raises(ProtocolError):
        parse_run(_run_lines(2, 3)[:-1], samples=6, batch=3)


def test_parse_run_rejects_garbled_line():
    lines = _run_lines(2, 3)
    lines[2] = "S 10�1 5"
    with pytest.raises(ProtocolError):
        parse_run(lines, samples=6, batch=3)


def test_parse_run_nofit():
    r = parse_run(["NOFIT 305184 98304", "OK"], samples=1000, batch=1000)
    assert r.status == "nofit"
    assert r.nofit == (305184, 98304)
    assert len(r.e2e) == 0


def test_parse_run_unsupported():
    r = parse_run(["UNSUPPORTED no such net on this board", "OK"], samples=10, batch=10)
    assert r.status == "unsupported" and r.reason == "no such net on this board"


def test_parse_check():
    lines = [f"Y {i} " + " ".join(f"{0.5 * i + j:.9g}" for j in range(8)) for i in range(16)]
    y = parse_check(lines + ["OK"], n_out=8)
    assert y.shape == (16, 8) and y.dtype == np.float32
    assert y[3, 2] == np.float32(3.5)
    with pytest.raises(ProtocolError):
        parse_check(lines[:15] + ["OK"], n_out=8)


# ---------------------------------------------------------------- Device / transport

class ScriptedTransport:
    """Replies to each written line from a script; None in a reply list = stall there."""

    def __init__(self, replies, boot_noise=()):
        self.replies = dict(replies)
        self.queue = list(boot_noise)
        self.written = []
        self.held = []  # lines "stuck in the bridge" until the next write

    def write_line(self, line):
        self.written.append(line)
        self.queue += self.held
        self.held = []
        if not line:
            return
        reply = self.replies[line.split()[0]]
        if None in reply:
            i = reply.index(None)
            self.queue += reply[:i]
            self.held = reply[i + 1:]
        else:
            self.queue += reply

    def read_line(self, timeout):
        return self.queue.pop(0) if self.queue else None

    def close(self):
        pass


def test_device_open_absorbs_boot_noise():
    t = ScriptedTransport({"HELLO": [INFO, "OK"]},
                          boot_noise=["ets Jun  8 2016 00:22:57", "��rst:0x1", "OK"])
    dev = Device(t, boot_timeout_s=1.0)
    info = dev.connect()
    assert info.fixture_hash == "0ae44000"


def test_device_recovers_stalled_reply_with_nudge():
    # The reply tail (DONE + OK) is held in the bridge until more device traffic.
    run = ["B 0", "S 5 5", "S 6 6", None, "DONE fires=0 duration_cycles=11", "OK"]
    t = ScriptedTransport({"HELLO": [INFO, "OK"], "RUN": run})
    dev = Device(t, nudge_after_s=0.0)
    dev.info = parse_hello([INFO, "OK"])
    rc = RunConfig("esp32", 64, "f32-portable", "relu", "ram", 0, 0, "same")
    cfg = load_config(CFG)
    r = dev.run(format_run(rc, cfg, samples=2, batch=2, warmup=0), samples=2, batch=2,
                line_timeout=0.05)
    assert list(r.e2e) == [5, 6]
    assert dev.nudges == 1
    # the nudge's own reply is discarded before the next command's reply
    t.replies["RUN"] = ["NOFIT 1 2", "OK"]
    r2 = dev.run("RUN x", samples=2, batch=2, line_timeout=0.05)
    assert r2.status == "nofit"


class LateDevice:
    """Firmware-like ordering: commands run one at a time, in order. The first RUN
    answers only after `late_s` (still busy when the host gives up on it)."""

    def __init__(self, late_s):
        import time
        self.time = time
        self.late_s = late_s
        self.cmds, self.out = [], []
        self.busy_until = None
        self.delayed = []
        self.n_run = 0
        self.written = []

    def write_line(self, line):
        self.written.append(line)
        if line:
            self.cmds.append(line)

    def _exec(self, line):
        tok = line.split()
        if tok[0] == "HELLO":
            self.out += [INFO, "OK"]
        elif tok[0] == "RUN":
            self.n_run += 1
            v = int(tok[1])
            reply = ["B 0"] + [f"S {v} {v}"] * int(tok[8]) + [
                "DONE fires=0 duration_cycles=1", "OK"]
            if self.n_run == 1:
                self.busy_until = self.time.monotonic() + self.late_s
                self.delayed = reply
            else:
                self.out += reply

    def read_line(self, timeout):
        if not self.out and self.busy_until is not None:
            if self.time.monotonic() < self.busy_until:
                self.time.sleep(min(timeout, 0.01))
                return None
            self.busy_until = None
            self.out += self.delayed
        while not self.out and self.cmds and self.busy_until is None:
            self._exec(self.cmds.pop(0))
        return self.out.pop(0) if self.out else None

    def close(self):
        pass


def test_resync_after_late_run_keeps_configs_apart():
    """A RUN that times out while the device is still busy must not leak its late
    reply into the retry or the next config (review finding, fix round 1)."""
    from mlpbench.protocol import ProtocolError as PE
    t = LateDevice(late_s=0.3)
    dev = Device(t, nudge_after_s=100.0)
    first = "RUN 64 f32-portable relu ram 0 0 same 3 3 0"
    with pytest.raises(PE):
        dev.run(first, samples=3, batch=3, line_timeout=0.1, nudge_after=100.0)
    discarded = dev.resync(line_timeout=1.0, hello_every=100.0)
    assert discarded >= 5  # the late B/S/DONE/OK of the first attempt
    retry = dev.run(first, samples=3, batch=3, line_timeout=1.0)
    assert list(retry.e2e) == [64, 64, 64]
    nxt = dev.run("RUN 128 i8-portable relu ram 0 0 same 3 3 0", samples=3, batch=3,
                  line_timeout=1.0)
    assert list(nxt.e2e) == [128, 128, 128]
    assert t.out == [] and t.cmds == []


def test_resync_times_out_when_device_is_silent():
    from mlpbench.protocol import ProtocolError as PE

    class Dead:
        def write_line(self, line): pass
        def read_line(self, timeout): return None
        def close(self): pass
    dev = Device(Dead(), nudge_after_s=100.0)
    with pytest.raises(PE):
        dev.resync(line_timeout=0.05, hello_every=0.01)
