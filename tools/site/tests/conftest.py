import json
import os

import pytest

META = {
    "run_id": "20261213T051203Z", "board": "esp32", "profile": "sparse",
    "only_isolation": False, "fixture_hash": "0ae44000", "status": "complete",
    "started_utc": "2026-12-13T05:12:03+00:00",
    "git": {"commit": "ae585aaa6847", "dirty": False},
    "device": {"board": "esp32", "chip": "ESP32-D0WD", "cpu_hz": 240000000,
               "compiler": "gcc-14.2.0", "flags": "-O2"},
    "runs": [{"n": 1000}, {"n": 2000}],
}


@pytest.fixture
def make_results(tmp_path):
    def make(name="res", meta=META, **over):
        d = tmp_path / name
        (d / "plots").mkdir(parents=True)
        (d / "report.md").write_text("# Report\n\n![a](plots/a.png)\n")
        (d / "plots" / "a.png").write_bytes(b"\x89PNG fake")
        (d / "samples.csv").write_bytes(os.urandom(1024) * 2048)  # 2 MB
        (d / "latency_model.json").write_text("{}")
        if meta is not None:
            (d / "meta.json").write_text(json.dumps({**meta, **over}))
        return d
    return make


@pytest.fixture
def docs(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    return d
