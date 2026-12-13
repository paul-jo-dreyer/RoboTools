import gzip
import os
import subprocess
from pathlib import Path

import pytest

from sitekit import keep as keep_mod
from sitekit.keep import KeepError, keep
from sitekit.page import render_experiment_page

SITE_SH = Path(__file__).resolve().parents[3] / "site.sh"


def test_keep_copies_and_gzips(make_results, docs):
    src = make_results()
    before = (src / "samples.csv").read_bytes()
    keep(src, "run-a", docs)
    dest = docs / "experiments" / "run-a"
    assert (dest / "samples.csv.gz").is_file()
    assert not (dest / "samples.csv").exists()
    assert gzip.decompress((dest / "samples.csv.gz").read_bytes()) == before
    assert (dest / "plots" / "a.png").is_file()
    assert (src / "samples.csv").read_bytes() == before


def test_keep_refuses_existing_slug(make_results, docs):
    src = make_results()
    keep(src, "run-a", docs)
    with pytest.raises(KeepError, match="--force"):
        keep(src, "run-a", docs)


def test_force_replaces_but_keeps_notes(make_results, docs):
    src = make_results()
    keep(src, "run-a", docs)
    dest = docs / "experiments" / "run-a"
    (dest / "notes.md").write_text("my notes")
    (dest / "old.txt").write_text("stale")
    gz = (dest / "samples.csv.gz").read_bytes()
    keep(src, "run-a", docs, force=True)
    assert (dest / "samples.csv.gz").read_bytes() == gz
    assert (dest / "notes.md").read_text() == "my notes"
    assert not (dest / "old.txt").exists()
    assert "## Notes" in (dest / "index.md").read_text()
    assert not [p for p in (docs / "experiments").iterdir() if p.name.startswith(".")]


def test_keep_refuses_oversize(make_results, docs):
    with pytest.raises(KeepError):
        keep(make_results(), "run-a", docs, max_bytes=1000)
    assert not (docs / "experiments" / "run-a").exists()
    assert not [p for p in (docs / "experiments").iterdir() if p.name.startswith(".")]


def test_keep_is_atomic(make_results, docs, monkeypatch):
    calls = []

    def boom(src, dst):
        calls.append(src)
        if len(calls) == 2:
            raise OSError("disk full")
        import shutil
        shutil.copy2(src, dst)

    monkeypatch.setattr(keep_mod, "_copy_file", boom)
    with pytest.raises(OSError):
        keep(make_results(), "run-a", docs)
    assert not (docs / "experiments" / "run-a").exists()
    assert not [p for p in (docs / "experiments").iterdir() if p.name.startswith(".")]


def test_force_failure_keeps_old(make_results, docs, monkeypatch):
    src = make_results()
    keep(src, "run-a", docs)
    monkeypatch.setattr(keep_mod, "_copy_file", lambda s, d: (_ for _ in ()).throw(OSError("x")))
    with pytest.raises(OSError):
        keep(src, "run-a", docs, force=True)
    assert (docs / "experiments" / "run-a" / "index.md").is_file()


def test_keep_without_meta(make_results, docs):
    keep(make_results(meta=None), "run-a", docs)
    assert "No metadata" in (docs / "experiments" / "run-a" / "index.md").read_text()


def test_page_provenance(make_results, docs):
    keep(make_results(), "run-a", docs)
    page = (docs / "experiments" / "run-a" / "index.md").read_text()
    for s in ("esp32", "0ae44000", "20261213T051203Z", "ae585aaa6847",
              "uv run mlpbench sweep --board esp32 --sparse", "3,000 samples",
              "(samples.csv.gz)", "(meta.json)", "(latency_model.json)"):
        assert s in page
    assert "\n# " not in page  # H1 comes from the embedded report
    assert '--8<-- "' in page and "experiments/run-a/report.md" in page


def test_page_adds_h1_when_report_has_none(tmp_path):
    d = tmp_path / "docs" / "experiments" / "x"
    d.mkdir(parents=True)
    (d / "report.md").write_text("no heading\n")
    assert "\n# My title\n" in render_experiment_page(d, None, "My title", "x")


def test_index_lists_experiments_newest_first(make_results, docs):
    keep(make_results("a", started_utc="2026-01-01T00:00:00+00:00"), "old-run", docs)
    keep(make_results("b", started_utc="2026-06-01T00:00:00+00:00"), "new-run", docs)
    idx = (docs / "experiments" / "index.md").read_text()
    assert idx.index("new-run/index.md") < idx.index("old-run/index.md")


def test_bad_slug_rejected(make_results, docs):
    with pytest.raises(KeepError):
        keep(make_results(), "Bad Slug", docs)


def test_keep_cli_from_other_cwd(make_results, docs, tmp_path):
    make_results()
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    env = {**os.environ, "SITE_DOCS_DIR": str(docs)}
    r = subprocess.run([str(SITE_SH), "keep", "../res", "--slug", "run-a"],
                       cwd=cwd, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (docs / "experiments" / "run-a" / "index.md").is_file()
    assert "git add" in r.stdout


def test_keep_removes_stale_temp_dirs(make_results, docs):
    stale = docs / "experiments" / ".tmp-run-a-1"
    stale.mkdir(parents=True)
    keep(make_results(), "run-a", docs)
    assert not stale.exists()


FENCED = "preamble\n\n```bash\n# run the controller\n```\n\n~~~\n# also code\n~~~\n\n# PID step response\n\ntext\n"


def _generic(tmp_path, report=FENCED):
    d = tmp_path / "gen"
    (d / "data").mkdir(parents=True)
    (d / "report.md").write_text(report)
    (d / "README.md").write_text("# readme\n")
    (d / "data" / "x.csv").write_text("a,b\n1,2\n")
    return d


def test_title_and_single_h1_ignore_fenced_comments(tmp_path, docs):
    keep(_generic(tmp_path), "gen", docs)
    page = (docs / "experiments" / "gen" / "index.md").read_text()
    assert 'title: "PID step response"' in page
    assert not [ln for ln in page.splitlines() if ln.startswith("# ")]
    assert "# PID step response" in FENCED


def test_page_h1_emitted_when_report_has_only_fenced_h1(tmp_path, docs):
    keep(_generic(tmp_path, "```\n# c\n```\n"), "gen", docs, title="T")
    page = (docs / "experiments" / "gen" / "index.md").read_text()
    assert page.count("\n# T\n") == 1


def test_keep_refuses_source_index_md(tmp_path, docs):
    d = _generic(tmp_path)
    (d / "index.md").write_text("x")
    with pytest.raises(KeepError, match="index.md"):
        keep(d, "gen", docs)


def test_raw_files_recurse_and_skip_plots_and_md(tmp_path, docs):
    d = _generic(tmp_path)
    (d / "plots").mkdir()
    (d / "plots" / "p.png").write_bytes(b"x")
    keep(d, "gen", docs)
    page = (docs / "experiments" / "gen" / "index.md").read_text()
    assert "- [data/x.csv](data/x.csv)" in page
    assert "p.png" not in page and "README" not in page
    assert "## Provenance: source and build metadata" in page


def test_index_table_escapes_brackets_and_pipes(tmp_path, docs):
    keep(_generic(tmp_path), "gen", docs, title="A [b] | c")
    idx = (docs / "experiments" / "index.md").read_text()
    assert "[A \\[b\\] \\| c](gen/index.md)" in idx


def test_strict_build_of_generic_fixture(tmp_path):
    pytest.importorskip("properdocs")
    import re
    import shutil
    import yaml
    d = tmp_path / "docs"
    (d / "experiments").mkdir(parents=True)
    (d / "index.md").write_text("# Home\n")
    src = _generic(tmp_path)
    (src / "data" / "x.csv").write_bytes(b"a,b\n" * 400_000)  # gzipped to x.csv.gz
    keep(src, "gen", d)
    assert (d / "experiments" / "gen" / "data" / "x.csv.gz").is_file()
    cfg = yaml.safe_load((Path(__file__).resolve().parents[3] / "properdocs.yml").read_text())
    root = Path(__file__).resolve().parents[3]
    cfg["docs_dir"] = str(d)
    cfg["site_dir"] = str(tmp_path / "site")
    cfg["markdown_extensions"] = [
        {"pymdownx.snippets": {"base_path": [str(d.parent), str(root)], "check_paths": True}}]
    (tmp_path / "properdocs.yml").write_text(yaml.safe_dump(cfg))
    r = subprocess.run(["properdocs", "build", "--strict", "-f", str(tmp_path / "properdocs.yml")],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    html = (tmp_path / "site" / "experiments" / "gen" / "index.html").read_text()
    assert len(re.findall(r"<h1[ >]", html)) == 1
    assert not (tmp_path / "site" / "experiments" / "gen" / "README").exists()
