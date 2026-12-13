import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mlpbench.config import load_config
from mlpbench.emit import emit_all, fmt_float
from mlpbench.netgen import make_net

CFG = Path(__file__).resolve().parents[1] / "bench.toml"


@pytest.fixture(scope="module")
def emitted(tmp_path_factory):
    cfg = load_config(CFG)
    d = tmp_path_factory.mktemp("gen")
    h = emit_all(cfg, d)
    return cfg, d, h


def test_emit_deterministic(emitted, tmp_path):
    cfg, d, h = emitted
    h2 = emit_all(cfg, tmp_path)
    assert h == h2 and len(h) == 8
    names = sorted(p.name for p in d.iterdir())
    assert names == sorted(p.name for p in tmp_path.iterdir())
    assert len(names) == 4
    for n in names:
        assert (d / n).read_bytes() == (tmp_path / n).read_bytes()
    assert f'#define MLPB_FIXTURE_HASH "{h}"' in (d / "mlpb_fixtures.hpp").read_text()


def test_emit_symbols_present(emitted):
    _, d, _ = emitted
    t = (d / "mlpb_net_128.hpp").read_text()
    for s in ["namespace mlpb::h128", "f32_blob_len", "i8_blob_gelu",
              "expected_i8_tanh", "i8_layout_relu", "f32_layout"]:
        assert s in t


def test_blob_offsets_consistent(emitted):
    _, d, _ = emitted
    t = (d / "mlpb_net_128.hpp").read_text()
    m = re.search(r"f32_blob_len\s*=\s*(\d+)", t)
    assert int(m.group(1)) == 32 * 128 + 128 + 128 * 128 + 128 + 128 * 8 + 8


def test_float_literals_roundtrip(emitted):
    cfg, d, _ = emitted
    t = (d / "mlpb_net_64.hpp").read_text()
    body = re.search(r"f32_blob\[\]\s*=\s*\{(.*?)\};", t, re.S).group(1)
    toks = [s.strip() for s in body.split(",") if s.strip()]
    assert all(s.endswith("f") for s in toks)
    got = np.array([np.float32(float(s[:-1])) for s in toks], dtype=np.float32)
    net = make_net(cfg, 64)
    want = np.concatenate([a.ravel() for w, b in zip(net.weights, net.biases)
                           for a in (w, b)])
    assert np.array_equal(got, want)


def test_fmt_float():
    assert fmt_float(1.0) == "1.0f"
    assert fmt_float(0.0) == "0.0f"
    assert fmt_float(-2.0) == "-2.0f"
    assert fmt_float(1e-5) == "9.99999975e-06f"
    assert fmt_float(0.1) == "0.100000001f"


@pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")
@pytest.mark.parametrize("flash", [None, "-DMLPB_FLASH="])
def test_headers_compile(emitted, tmp_path, flash):
    _, d, _ = emitted
    for hdr in sorted(d.glob("*.hpp")):
        src = tmp_path / "t.cpp"
        src.write_text(f'#include "{d / "mlpb_fixtures.hpp"}"\n#include "{hdr}"\n'
                       f'#include "{hdr}"\n')
        cmd = ["g++", "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", str(src)]
        if flash is not None:
            cmd.insert(1, flash)
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
