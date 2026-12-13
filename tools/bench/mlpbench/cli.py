"""mlpbench command line: `gen`, `sweep`, `report`."""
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


def _cmd_sweep(args: argparse.Namespace) -> int:
    from . import sweep as sw
    from .config import load_config

    cfg = load_config(Path(args.config))
    out = sw.sweep(cfg, args.board, args.port, Path(args.resume) if args.resume else None,
                   flash=args.flash, quick=args.quick, sparse=args.sparse,
                   only_isolation=args.only_isolation)
    print(f"results: {out}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from . import report as rp
    from .config import load_config

    headroom = args.headroom if args.headroom is not None \
        else load_config(Path(args.config)).headroom
    dirs = [Path(d) for d in args.dirs]
    for d in dirs:
        print(f"report: {rp.write_report(d, headroom)}")
    if len(dirs) > 1:
        out = Path(args.out) if args.out else REPO_ROOT / "results/comparison"
        print(f"comparison: {rp.write_comparison(dirs, out, headroom)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mlpbench")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen", help="generate C++ weight/fixture headers")
    g.add_argument("--config", default=str(REPO_ROOT / "tools/bench/bench.toml"))
    g.add_argument("--out", default=str(REPO_ROOT / "test_data/mlp/generated"))
    g.set_defaults(func=_cmd_gen)
    s = sub.add_parser("sweep", help="run the benchmark matrix on a board over serial")
    s.add_argument("--config", default=str(REPO_ROOT / "tools/bench/bench.toml"))
    s.add_argument("--board", required=True)
    s.add_argument("--port", required=True)
    s.add_argument("--flash", action="store_true", help="upload the firmware first (pio)")
    prof = s.add_mutually_exclusive_group()
    prof.add_argument("--quick", action="store_true", help="[profiles.quick] smoke sweep")
    prof.add_argument("--sparse", action="store_true", help="[profiles.sparse] subset")
    s.add_argument("--only-isolation", action="store_true",
                   help="keep only rate_hz=0 body_us=0 configs (composes with profiles)")
    s.add_argument("--resume", metavar="DIR", help="continue an interrupted sweep in DIR")
    s.set_defaults(func=_cmd_sweep)
    r = sub.add_parser("report", help="summary tables, plots and report.md for sweep dirs")
    r.add_argument("dirs", nargs="+", metavar="DIR", help="results/<board>/<run_id>; several "
                   "dirs also write a board comparison")
    r.add_argument("--config", default=str(REPO_ROOT / "tools/bench/bench.toml"))
    r.add_argument("--headroom", type=float, help="override [report] headroom")
    r.add_argument("--out", help="comparison output dir (default results/comparison)")
    r.set_defaults(func=_cmd_report)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
