from pathlib import Path

from mlpbench.config import expand_matrix, load_config

CFG = Path(__file__).resolve().parents[1] / "bench.toml"


def test_expand_matrix_counts():
    cfg = load_config(CFG)
    assert len(expand_matrix(cfg, "esp32")) == 3 * 4 * 2 * 2 * (1 + 8 * 2)
    # 3 hidden * 4 act * 3 kernels * 3 placements * (1 none + 8 rate/body, core=same)
    assert len(expand_matrix(cfg, "teensy41")) == 3 * 4 * 3 * 3 * (1 + 8)


def test_duty_rule_skips_50k_20us():
    runs = expand_matrix(load_config(CFG), "esp32")
    pairs = {(r.rate_hz, r.body_us) for r in runs}
    assert (50000, 20) not in pairs
    assert (50000, 5) in pairs


def test_none_disturbance_encoding():
    runs = expand_matrix(load_config(CFG), "esp32")
    none = [r for r in runs if r.rate_hz == 0 or r.body_us == 0]
    assert none
    assert all(r.rate_hz == 0 and r.body_us == 0 and r.core == "same" for r in none)
    assert len({r.key() for r in runs}) == len(runs)
