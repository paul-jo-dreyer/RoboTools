"""`python -m sitekit keep|new ...` (normally run through ./site.sh)."""
import argparse
import os
import sys
from pathlib import Path

from .keep import KeepError, keep
from .new import new_page

ROOT = Path(__file__).resolve().parents[3]


def _docs_dir() -> Path:
    return Path(os.environ.get("SITE_DOCS_DIR") or ROOT / "docs")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sitekit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keep", help="copy a results folder into docs/experiments/<slug>/")
    k.add_argument("results_dir")
    k.add_argument("--slug", required=True)
    k.add_argument("--title")
    k.add_argument("--force", action="store_true")
    n = sub.add_parser("new", help="create a page stub under docs/")
    n.add_argument("rel_path")
    n.add_argument("title")
    args = ap.parse_args(argv)

    docs = _docs_dir()
    try:
        if args.cmd == "keep":
            base = Path(os.environ.get("SITEKIT_CALLER_CWD") or Path.cwd())
            src = (base / args.results_dir).resolve()
            written = keep(src, args.slug, docs, title=args.title, force=args.force)
            total = sum(f.stat().st_size for f in written[0].rglob("*") if f.is_file())
            print(f"kept {src} as {written[0]} ({total / 1e6:.1f} MB)")
            print("to commit:")
            for p in written:
                try:
                    p = p.relative_to(Path.cwd())
                except ValueError:
                    pass
                print(f"  git add {p}")
        else:
            print(f"created {new_page(docs, args.rel_path, args.title)}")
    except (KeepError, FileExistsError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
