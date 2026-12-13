"""mlpbench command line. Later tasks add `sweep` and `report`."""
from __future__ import annotations

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _cmd_gen(args: argparse.Namespace) -> int:
    from .config import load_config
    from .emit import emit_all

    cfg = load_config(Path(args.config))
    out = Path(args.out)
    h = emit_all(cfg, out)
    files = sorted(out.glob("*.hpp"))
    print(f"fixture_hash={h}")
    for f in files:
        print(f"wrote {f} ({f.stat().st_size} bytes)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mlpbench")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen", help="generate C++ weight/fixture headers")
    g.add_argument("--config", default=str(REPO_ROOT / "tools/bench/bench.toml"))
    g.add_argument("--out", default=str(REPO_ROOT / "test_data/mlp/generated"))
    g.set_defaults(func=_cmd_gen)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
