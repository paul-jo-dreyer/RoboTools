"""`keep`: copy a results folder into docs/experiments/<slug>/ and write its page."""
import gzip
import json
import os
import re
import shutil
from pathlib import Path

from .page import ROOT, first_h1, render_experiment_page, render_experiments_index

SLUG_RE = re.compile(r"[a-z0-9-]+")


class KeepError(Exception):
    """Refusal with a one-line message."""


def _copy_file(src: Path, dst: Path) -> None:
    shutil.copy2(src, dst)


def _gzip_file(src: Path, dst: Path) -> None:
    with open(src, "rb") as f, gzip.GzipFile(dst, "wb", compresslevel=6, mtime=0) as g:
        shutil.copyfileobj(f, g, 1 << 20)


def keep(results_dir: Path, slug: str, docs_dir: Path, title: str | None = None,
         force: bool = False, max_bytes: int = 52_428_800,
         gzip_over: int = 1_048_576) -> list[Path]:
    if not SLUG_RE.fullmatch(slug):
        raise KeepError(f"bad slug {slug!r}: use lowercase letters, digits and hyphens")
    results_dir = Path(results_dir)
    if not (results_dir / "report.md").is_file():
        raise KeepError(f"{results_dir} has no report.md")
    exp = docs_dir / "experiments"
    dest = exp / slug
    if (results_dir / "index.md").exists():
        raise KeepError(f"{results_dir} has its own index.md; rename it (the page is generated as index.md)")
    if dest.exists() and not force:
        raise KeepError(f"{dest} exists; pass --force to replace it (notes.md is kept)")

    meta = None
    mp = results_dir / "meta.json"
    if mp.is_file():
        try:
            meta = json.loads(mp.read_text())
        except ValueError:
            raise KeepError(f"{mp} is not valid JSON")
    if title is None:
        title = first_h1((results_dir / "report.md").read_text()) or slug

    exp.mkdir(parents=True, exist_ok=True)
    tmp = exp / f".tmp-{slug}-{os.getpid()}"
    old = exp / f".old-{slug}-{os.getpid()}"
    for stale in (*exp.glob(f".tmp-{slug}-*"), *exp.glob(f".old-{slug}-*")):
        shutil.rmtree(stale, ignore_errors=True)
    try:
        tmp.mkdir()
        for src in sorted(results_dir.rglob("*")):
            rel = src.relative_to(results_dir)
            if src.is_dir():
                (tmp / rel).mkdir(parents=True, exist_ok=True)
            elif src.suffix == ".csv" and src.stat().st_size > gzip_over:
                _gzip_file(src, tmp / (str(rel) + ".gz"))
            else:
                _copy_file(src, tmp / rel)
        for f in tmp.rglob("*"):
            if f.is_file() and f.stat().st_size > max_bytes:
                raise KeepError(f"{f.relative_to(tmp)} is {f.stat().st_size / 1e6:.1f} MB "
                                f"after compression; limit is {max_bytes / 1e6:.1f} MB")
        if force and (dest / "notes.md").is_file():
            shutil.copy2(dest / "notes.md", tmp / "notes.md")
        try:
            source = results_dir.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            source = str(results_dir.resolve())
        (tmp / "index.md").write_text(render_experiment_page(tmp, meta, title, slug, source))
        if dest.exists():
            os.replace(dest, old)
        os.replace(tmp, dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        if old.exists() and not dest.exists():
            os.replace(old, dest)
        raise
    shutil.rmtree(old, ignore_errors=True)

    index = exp / "index.md"
    index.write_text(render_experiments_index(docs_dir))
    return [dest, index]
