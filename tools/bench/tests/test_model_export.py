import json

import numpy as np
import pytest

from mlpbench.model_export import QUANTILE_LEVELS, export_model
from test_report import make_df, make_meta, run_entry
import pandas as pd


def _export(tmp_path, df, meta):
    p = export_model(df, meta, tmp_path / "latency_model.json")
    return json.loads(p.read_text())


def test_model_excludes_nofit(tmp_path):
    df = make_df(np.arange(1, 1001))
    meta = make_meta([run_entry(1000)], nofit=[{
        "hidden": 256, "kernel": "f32-portable", "activation": "relu", "placement": "ram",
        "rate_hz": 0, "body_us": 0, "core": "same", "bytes_needed": 9, "capacity": 1}],
        unsupported=[{"hidden": 64, "kernel": "i8-cmsisnn", "activation": "relu",
                      "placement": "ram", "rate_hz": 0, "body_us": 0, "core": "same"}])
    m = _export(tmp_path, df, meta)
    assert [c["hidden"] for c in m["configs"]] == [64]
    assert all(c["kernel"] != "i8-cmsisnn" for c in m["configs"])


def test_model_uses_e2e(tmp_path):
    df = make_df(np.arange(1, 1001), kernel="i8-portable", kern_us=np.arange(1, 1001) / 10)
    m = _export(tmp_path, df, make_meta([run_entry(1000, kernel="i8-portable")]))
    q = m["configs"][0]["quantiles_us"]
    assert q[0] == 1 and q[-1] == 1000
    assert q[QUANTILE_LEVELS.index(50)] == pytest.approx(500.5)


def test_schema_version(tmp_path):
    m = _export(tmp_path, make_df(np.arange(1, 1001)), make_meta([run_entry(1000)]))
    assert m["schema_version"] == 1
    assert m["quantile_levels"] == QUANTILE_LEVELS
    assert m["unit"] == "us" and m["cpu_hz"] == 240_000_000 and m["board"] == "esp32"
    c = m["configs"][0]
    assert c["n"] == 1000 and c["flagged"] is False and "low_n" not in c
    assert len(c["quantiles_us"]) == len(QUANTILE_LEVELS)


def test_flagged_and_low_n_kept(tmp_path):
    df = pd.concat([make_df(np.arange(1, 101), rate=10000, body=5)])
    run = run_entry(100, rate=10000, body=5, fires=1)  # far from expected
    c = _export(tmp_path, df, make_meta([run]))["configs"][0]
    assert c["flagged"] is True and c["low_n"] is True and c["n"] == 100
