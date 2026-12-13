import dataclasses
from pathlib import Path

from mlpbench.config import expand_matrix, load_config

CFG = Path(__file__).resolve().parents[1] / "bench.toml"


def test_expand_matrix_counts():
    cfg = load_config(CFG)
    # 3 hidden * 4 act * 2 kernels * 2 placements * (isolation + 3 points)
    assert len(expand_matrix(cfg, "esp32")) == 3 * 4 * 2 * 2 * (1 + 3)
    # teensy41 has one core: the `other` point is skipped
    assert len(expand_matrix(cfg, "teensy41")) == 3 * 4 * 3 * 3 * (1 + 2)


def test_duty_rule_skips_points_over_max_duty():
    cfg = load_config(CFG)
    cfg = dataclasses.replace(cfg, points=cfg.points + [(50000, 20, "same")])
    pairs = {(r.rate_hz, r.body_us) for r in expand_matrix(cfg, "esp32")}
    assert (50000, 20) not in pairs  # 100% duty > max_duty 0.5
    assert (50000, 1) in pairs


def test_none_disturbance_encoding():
    runs = expand_matrix(load_config(CFG), "esp32")
    none = [r for r in runs if r.rate_hz == 0 or r.body_us == 0]
    assert none
    assert all(r.rate_hz == 0 and r.body_us == 0 and r.core == "same" for r in none)
    assert len({r.key() for r in runs}) == len(runs)
