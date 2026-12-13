import json

import numpy as np
import pytest

from robotools.latency_model import LatencyModel

LEVELS = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9, 100]


def cfg(hidden=64, rate_hz=0, body_us=0, core="same", base=100.0):
    return {"hidden": hidden, "kernel": "f32-portable", "activation": "relu",
            "placement": "ram", "rate_hz": rate_hz, "body_us": body_us, "core": core,
            "n": 1000, "flagged": False,
            "quantiles_us": [base + 2 * i for i in range(len(LEVELS))]}


@pytest.fixture
def model(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"schema_version": 1, "board": "esp32", "chip": "x",
                             "cpu_hz": 240000000, "unit": "us", "quantile_levels": LEVELS,
                             "configs": [cfg(), cfg(128, base=300.0),
                                         cfg(64, 10000, 5, "other", 150.0)]}))
    return LatencyModel.load(p)


def test_sampler_bounds(model):
    s = model.sampler(hidden=64, kernel="f32-portable", activation="relu", placement="ram")
    x = s.sample(np.random.default_rng(0), 10000)
    assert x.shape == (10000,) and x.min() >= 100.0 and x.max() <= 122.0


def test_sampler_median(model):
    s = model.sampler(hidden=128, kernel="f32-portable", activation="relu", placement="ram")
    x = s.sample(np.random.default_rng(1), 10000)
    assert np.median(x) == pytest.approx(300.0 + 2 * 5, rel=0.02)
    assert isinstance(s.sample(np.random.default_rng(1)), float)


def test_disturbed_key(model):
    s = model.sampler(hidden=64, kernel="f32-portable", activation="relu", placement="ram",
                      rate_hz=10000, body_us=5, core="other")
    assert s.sample(np.random.default_rng(0)) >= 150.0
    assert len(model.keys()) == 3


def test_unknown_key_raises(model):
    with pytest.raises(KeyError) as e:
        model.sampler(hidden=65, kernel="f32-portable", activation="relu", placement="ram")
    assert "hidden=64" in str(e.value)
