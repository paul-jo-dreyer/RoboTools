import csv
import time
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from mlpbench.cli import main as cli_main
from mlpbench.config import expand_profile, load_config
from mlpbench.device import Device
from mlpbench.netgen import make_inputs, make_net
from mlpbench.quantize import forward_i8, quantize_net
from mlpbench.reference import forward_f32
from mlpbench.sweep import CSV_COLUMNS, sweep
import mlpbench.sweep as sw

CFG_PATH = Path(__file__).resolve().parents[1] / "bench.toml"
HASH = "0ae44000"


class Unplugged(Exception):
    pass


@lru_cache(maxsize=None)
def _expected(hidden, kernel, act):
    cfg = load_config(CFG_PATH)
    inputs = make_inputs(cfg)
    x = inputs[:cfg.n_check]
    net = make_net(cfg, hidden)
    if kernel.startswith("f32"):
        return forward_f32(net, act, x)
    return forward_i8(quantize_net(net, act, inputs, cfg.per_channel), x)[0]


class FakeBoard:
    """In-memory ESP32: answers HELLO/CHECK/RUN like the firmware does."""

    def __init__(self, fixture_hash=HASH, fail_on_run=None, corrupt_i8=False,
                 nofit=frozenset(), late_run=None, late_s=0.0):
        self.hash = fixture_hash
        self.fail_on_run = fail_on_run      # raise when this (1-based) real RUN arrives
        self.corrupt_i8 = corrupt_i8
        self.nofit = nofit                  # {(kernel, placement)}
        self.runs = []                      # real (non-probe) RUN lines
        self.probes = []
        self.queue = []
        # late_run: this (1-based) real RUN answers only after late_s; meanwhile
        # later commands wait their turn, as on the firmware (one command at a time).
        self.late_run, self.late_s = late_run, late_s
        self.busy_until, self.delayed, self.pending = None, [], []

    # Transport
    def write_line(self, line):
        if self.busy_until is not None:
            self.pending.append(line)
            return
        self._exec(line)

    def _exec(self, line):
        tok = line.split()
        if not tok:
            return
        if tok[0] == "HELLO":
            self.queue += [f"INFO board=esp32 chip=fake cpu_hz=240000000 overhead_cycles=1 "
                           f"fixture_hash={self.hash} compiler=gcc flags=-O2 ram_cap=150000",
                           "OK"]
        elif tok[0] == "CHECK":
            h, k, a = int(tok[1]), tok[2], tok[3]
            y = np.array(_expected(h, k, a), dtype=np.float32)
            if self.corrupt_i8 and k.startswith("i8") and a == "tanh":
                cfg = load_config(CFG_PATH)
                q = quantize_net(make_net(cfg, h), a, make_inputs(cfg), cfg.per_channel)
                y[3, 1] += np.float32(q.out_scale)  # one LSB
            for i, row in enumerate(y):
                self.queue.append(f"Y {i} " + " ".join("%.9g" % v for v in row))
            self.queue.append("OK")
        elif tok[0] == "RUN":
            self._run(line, tok)
        else:
            self.queue.append("ERR unknown command")

    def _run(self, line, tok):
        h, k, a, p = int(tok[1]), tok[2], tok[3], tok[4]
        rate, samples, batch, warmup = int(tok[5]), int(tok[8]), int(tok[9]), int(tok[10])
        probe = (samples, batch, warmup) == (sw.PROBE_SAMPLES, sw.PROBE_BATCH, sw.PROBE_WARMUP)
        if probe:
            self.probes.append(line)
        else:
            self.runs.append(line)
            if self.fail_on_run is not None and len(self.runs) == self.fail_on_run:
                raise Unplugged(line)
        if not probe and len(self.runs) == self.late_run:
            saved, self.queue = self.queue, []
            self._reply(h, k, p, rate, samples, batch)
            self.delayed, self.queue = self.queue, saved
            self.busy_until = time.monotonic() + self.late_s
            return
        self._reply(h, k, p, rate, samples, batch)

    def _reply(self, h, k, p, rate, samples, batch):
        if (k, p) in self.nofit:
            self.queue += ["NOFIT 305184 98304", "OK"]
            return
        base = 24000 + h * 10 + (500 if p == "flash" else 0)
        done = 0
        b = 0
        while done < samples:
            n = min(batch, samples - done)
            self.queue.append(f"B {b}")
            for i in range(n):
                self.queue.append(f"S {base + (done + i) % 7} {base - 100}")
            done += n
            b += 1
        dur = base * samples
        fires = rate * dur // 240_000_000
        self.queue += [f"DONE fires={fires} duration_cycles={dur}", "OK"]

    def read_line(self, timeout):
        if not self.queue and self.busy_until is not None:
            if time.monotonic() < self.busy_until:
                time.sleep(min(timeout, 0.01))
                return None
            self.busy_until = None
            self.queue += self.delayed
            pending, self.pending = self.pending, []
            for line in pending:
                self.write_line(line)
        return self.queue.pop(0) if self.queue else None

    def close(self):
        pass


def _sweep(board, out_dir, **kw):
    cfg = load_config(CFG_PATH)
    return sweep(cfg, "esp32", "/dev/fake", out_dir, flash=False, quick=True,
                 device_factory=lambda port, baud: Device(board, boot_timeout_s=0.2,
                                                          nudge_after_s=60.0),
                 tool_info=lambda: {"pio": "fake"}, log=lambda *a: None, **kw)


def _rows(out_dir):
    with open(Path(out_dir) / "samples.csv", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        return header, list(r)


def test_profile_counts():
    cfg = load_config(CFG_PATH)
    # quick: H=64 only, rates {0, 10000} -> isolation + 10 kHz same + 10 kHz other
    assert len(expand_profile(cfg, "esp32", "quick")) == 16 * 3
    full = expand_profile(cfg, "esp32")
    assert len(full) == 48 + 48 * 3 == 192
    assert all(r.rate_hz == 0 for r in full[:48])  # isolation first
    assert {(r.rate_hz, r.body_us, r.core) for r in full[48:]} == {
        (10000, 5, "same"), (10000, 5, "other"), (50000, 1, "same")}
    # teensy has no `other` core: that disturbance is skipped there
    assert len(expand_profile(cfg, "teensy41")) == 108 + 108 * 2


def test_only_isolation_count():
    cfg = load_config(CFG_PATH)
    runs = expand_profile(cfg, "esp32", only_isolation=True)
    assert len(runs) == 48
    assert all(r.rate_hz == 0 and r.body_us == 0 and r.core == "same" for r in runs)
    assert len(expand_profile(cfg, "esp32", "quick", only_isolation=True)) == 16


def test_full_matrix_isolation_first():
    cfg = load_config(CFG_PATH)
    runs = expand_profile(cfg, "esp32")
    n_iso = sum(r.rate_hz == 0 for r in runs)
    assert n_iso == 48 and all(r.rate_hz == 0 for r in runs[:n_iso])


def test_quick_sweep_writes_dataset(tmp_path):
    board = FakeBoard()
    out = _sweep(board, tmp_path / "run")
    header, rows = _rows(out)
    assert header == CSV_COLUMNS
    assert len(board.runs) == 48
    assert len(rows) == 48 * 1000
    first = rows[0]
    assert first[:9] == ["esp32", "64", "f32-portable", "relu", "ram", "0", "0", "same", "0"]
    assert first[9:11] == ["0", "0"]
    assert float(first[12]) == pytest.approx(int(first[11]) / 240.0)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["device"]["extra"] == {"ram_cap": "150000"}
    assert meta["device"]["fixture_hash"] == HASH
    assert len(meta["runs"]) == 48 and meta["status"] == "complete"
    assert all(r["samples"] == 1000 for r in meta["runs"])
    acc = meta["accuracy"]
    assert set(acc) == {f"64/{k}/{a}" for k in ("f32-portable", "i8-portable")
                        for a in ("relu", "gelu", "sigmoid", "tanh")}
    assert acc["64/i8-portable/relu"]["bitexact"] is True
    assert "rel_rms" in acc["64/i8-portable/relu"]
    # one probe per net/placement, isolation, reused for its disturbance variants
    assert len(board.probes) == 16
    # isolation-first ordering on the wire
    rates = [int(l.split()[5]) for l in board.runs]
    assert rates == sorted(rates, key=lambda r: r != 0)


def test_hash_mismatch_aborts(tmp_path):
    board = FakeBoard(fixture_hash="deadbeef")
    with pytest.raises(SystemExit) as e:
        _sweep(board, tmp_path / "run")
    assert "--flash" in str(e.value) and "deadbeef" in str(e.value)
    assert board.runs == [] and board.probes == []


def test_sweep_check_bitexact_failure_aborts(tmp_path):
    board = FakeBoard(corrupt_i8=True)
    with pytest.raises(SystemExit) as e:
        _sweep(board, tmp_path / "run")
    assert "i8-portable" in str(e.value)
    assert board.runs == [] and board.probes == []


def test_sweep_resume_skips_completed(tmp_path):
    out = tmp_path / "run"
    first = FakeBoard(fail_on_run=4)
    with pytest.raises(Unplugged):
        _sweep(first, out)
    done = first.runs[:3]
    _, rows = _rows(out)
    assert len(rows) == 3 * 1000

    second = FakeBoard()
    _sweep(second, out)
    assert not set(done) & set(second.runs)
    assert len(second.runs) == 48 - 3
    _, rows = _rows(out)
    assert len(rows) == 48 * 1000
    keys = [tuple(r[:8]) + (r[9],) for r in rows]
    assert len(keys) == len(set(keys))


def test_resume_drops_rows_of_unrecorded_config(tmp_path):
    """Rows written but not yet recorded in meta (crash between the two) are redone."""
    out = tmp_path / "run"
    with pytest.raises(Unplugged):
        _sweep(FakeBoard(fail_on_run=3), out)
    meta = json.loads((out / "meta.json").read_text())
    meta["runs"] = meta["runs"][:1]
    (out / "meta.json").write_text(json.dumps(meta))
    second = FakeBoard()
    _sweep(second, out)
    assert len(second.runs) == 48 - 1
    _, rows = _rows(out)
    assert len(rows) == 48 * 1000


def test_sweep_records_nofit(tmp_path):
    board = FakeBoard(nofit={("f32-portable", "ram")})
    out = _sweep(board, tmp_path / "run")
    meta = json.loads((out / "meta.json").read_text())
    nf = meta["nofit"]
    assert len(nf) == 4 * 3  # 4 activations x (isolation + 2 disturbances)
    assert nf[0]["bytes_needed"] == 305184 and nf[0]["capacity"] == 98304
    assert not any(" f32-portable " in l and " ram " in l for l in board.runs)
    _, rows = _rows(out)
    assert len(rows) == (48 - 12) * 1000


def test_cli_sweep_flags(monkeypatch):
    seen = {}

    def fake_sweep(cfg, board, port, out_dir, flash, quick, **kw):
        seen.update(board=board, port=port, out_dir=out_dir, flash=flash, quick=quick, **kw)
        return Path("/x")

    monkeypatch.setattr("mlpbench.sweep.sweep", fake_sweep)
    assert cli_main(["sweep", "--board", "esp32", "--port", "/dev/ttyUSB0",
                     "--only-isolation", "--resume", "/tmp/r"]) == 0
    assert seen["only_isolation"] is True and "sparse" not in seen
    assert seen["out_dir"] == Path("/tmp/r") and seen["quick"] is False


def test_late_run_reply_is_not_assigned_to_another_config(tmp_path, monkeypatch):
    """Review fix round 1: RUN #2 times out while the device is still busy. The host
    must resync (HELLO, discard until INFO+OK) before retrying, so every config's
    rows carry that config's own cycle counts."""
    import mlpbench.sweep as sw
    monkeypatch.setattr(sw, "MIN_LINE_TIMEOUT_S", 0.2)
    board = FakeBoard(late_run=2, late_s=0.5)  # RUN line timeout here is ~0.3 s
    out = _sweep(board, tmp_path / "run")
    meta = json.loads((out / "meta.json").read_text())
    assert meta["sessions"][-1]["retries"] == 1
    assert len(meta["runs"]) == 48 and meta["failed"] == []
    _, rows = _rows(out)
    assert len(rows) == 48 * 1000
    # FakeBoard's e2e = 24000 + 10*H + 500*(flash) + pass%7: check every row's config
    for r in rows:
        base = 24000 + int(r[1]) * 10 + (500 if r[4] == "flash" else 0)
        assert int(r[11]) - base == int(r[9]) % 7, r


def test_plan_warmup_caps_time_on_slow_nets():
    assert sw.plan_warmup(150e-6, 50) == 50            # fast net: full warmup
    assert sw.plan_warmup(0.042, 50) == 5              # 42 ms/pass: floor(0.25 / 0.042)
    assert sw.plan_warmup(1.0, 50) == 1                # never below one pass


def test_plan_samples_hard_time_cap():
    # 3 s budget, min 50: a 42 ms net gets 71 samples, a 150 us net hits the 10000 cap
    assert sw.plan_samples(0.042, 3.0, 50, 10000, 1000) == (71, 71)
    assert sw.plan_samples(150e-6, 3.0, 50, 10000, 1000) == (10000, 1000)
