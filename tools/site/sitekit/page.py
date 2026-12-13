"""Markdown generation for experiment pages and the experiments index."""
import datetime as dt
import json
import re
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[3]


def first_h1(text: str) -> str | None:
    """Text of the first ATX H1 outside ``` or ~~~ fenced code blocks."""
    fence = None
    for ln in text.splitlines():
        m = re.match(r" {0,3}(`{3,}|~{3,})", ln)
        if m:
            mark = m.group(1)
            if fence is None:
                fence = mark
            elif mark[0] == fence[0] and len(mark) >= len(fence):
                fence = None
            continue
        if fence is None and re.match(r"# +\S", ln):
            return ln[2:].strip()
    return None


def _q(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def _repo_path(docs_dir: Path, rel: str) -> str:
    """Path to embed with pymdownx.snippets (base_path is the repo root)."""
    p = (docs_dir / rel).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _commit(git) -> str | None:
    if isinstance(git, dict):
        c = git.get("commit")
        if c and git.get("dirty"):
            c += " (dirty)"
        return c
    return git or None


def page_date(meta: dict | None) -> str:
    started = (meta or {}).get("started_utc")
    return started[:10] if started else dt.date.today().isoformat()


def provenance_items(meta: dict, source: str | None) -> list[tuple[str, str]]:
    dev = meta.get("device") or {}
    dev = dev if isinstance(dev, dict) else {}
    board = meta.get("board") or dev.get("board")
    runs = meta.get("runs")
    counts = None
    if isinstance(runs, list):
        vals = [r.get("n", r.get("samples")) for r in runs if isinstance(r, dict)]
        vals = [v for v in vals if isinstance(v, int)]
        if vals:
            counts = f"{sum(vals):,} samples over {len(vals)} runs"
    cpu = dev.get("cpu_hz")
    items = [
        ("board", board),
        ("chip", dev.get("chip")),
        ("cpu", f"{cpu / 1e6:g} MHz" if isinstance(cpu, (int, float)) else None),
        ("compiler", dev.get("compiler") and f"`{dev['compiler']}`"),
        ("flags", dev.get("flags") and f"`{dev['flags']}`"),
        ("fixture hash", (meta.get("fixture_hash") or dev.get("fixture_hash")) and
         f"`{meta.get('fixture_hash') or dev.get('fixture_hash')}`"),
        ("git commit", _commit(meta.get("git"))),
        ("run id", meta.get("run_id")),
        ("profile", meta.get("profile")),
        ("only isolation", meta.get("only_isolation")),
        ("sample counts", counts),
    ]
    if runs is not None and board:
        cmd = f"uv run mlpbench sweep --board {board}"
        if meta.get("profile"):
            cmd += f" --{meta['profile']}"
        if meta.get("only_isolation"):
            cmd += " --only-isolation"
        items.append(("reproduce", f"`{cmd}`"))
    items.append(("original path", source and f"`{source}`"))
    return [(k, str(v)) for k, v in items if v not in (None, "")]


def render_experiment_page(dest: Path, meta: dict | None, title: str, slug: str,
                           source: str | None = None) -> str:
    """Page markdown. `dest` holds the files; `slug` names the final location.

    The report is embedded with pymdownx.snippets. It supplies the page's H1;
    when the report has none, the page title is emitted as H1.
    """
    docs_dir = dest.parent.parent
    tags: list[str] = []
    m = meta or {}
    dev = m.get("device") if isinstance(m.get("device"), dict) else {}
    for t in (m.get("board") or dev.get("board"), m.get("profile"), dev.get("chip")):
        if t:
            tags.append(str(t))
    if "runs" in m:
        tags.append("experiment: mlp-bench")
    fm = ["---", f"title: {_q(title)}", f"date: {page_date(meta)}"]
    if m.get("started_utc"):
        fm.append(f"started_utc: {_q(m['started_utc'])}")
    for k in ("board", "profile", "run_id"):
        if m.get(k):
            fm.append(f"{k}: {_q(str(m[k]))}")
    fm.append("tags:" if tags else "tags: []")
    fm += [f"  - {_q(t)}" for t in tags]
    fm += ["---", ""]

    out = fm
    report = dest / "report.md"
    text = report.read_text(errors="replace") if report.exists() else ""
    if first_h1(text) is None:
        out += [f"# {title}", ""]
    snippet = _repo_path(docs_dir, f"experiments/{slug}/report.md")
    out += [f'--8<-- "{snippet}"', ""]

    out += ["## Provenance: source and build metadata", ""]
    if meta:
        out += [f"- {k}: {v}" for k, v in provenance_items(meta, source)]
    else:
        out += ["No metadata: this folder had no `meta.json`."]
        if source:
            out += ["", f"- original path: `{source}`"]
    out += ["", "## Raw data files", ""]
    raw = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*")
                 if p.is_file() and p.suffix != ".md"
                 and p.relative_to(dest).parts[0] != "plots")
    out += [f"- [{n}]({quote(n)})" for n in raw] or ["No raw data files."]
    if (dest / "notes.md").exists():
        out += ["", "## Notes", "",
                f'--8<-- "{_repo_path(docs_dir, f"experiments/{slug}/notes.md")}"']
    return "\n".join(out) + "\n"


def _front_matter(path: Path) -> dict:
    lines = path.read_text().splitlines()
    fm: dict = {}
    if not lines or lines[0] != "---":
        return fm
    for ln in lines[1:]:
        if ln == "---":
            break
        k, sep, v = ln.partition(": ")
        if sep:
            try:
                fm[k] = json.loads(v)
            except ValueError:
                fm[k] = v
    return fm


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("]", "\\]").replace("[", "\\[")


def render_experiments_index(docs_dir: Path) -> str:
    rows = []
    for page in (docs_dir / "experiments").glob("*/index.md"):
        if page.parent.name.startswith("."):
            continue
        fm = _front_matter(page)
        rows.append((fm.get("started_utc") or str(fm.get("date", "")), page.parent.name, fm))
    rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
    out = ["---", 'title: "Experiments"', "---", "", "# Experiments: kept runs, newest first", ""]
    if not rows:
        out.append("No experiments kept yet. See the home page for `./site.sh keep`.")
    else:
        out += ["| Date | Title | Board | Profile | Run id |", "|---|---|---|---|---|"]
        for _, slug, fm in rows:
            cells = [str(fm.get("date", "")), f"[{_esc(str(fm.get('title', slug)))}]({slug}/index.md)",
                     fm.get("board", ""), fm.get("profile", ""), fm.get("run_id", "")]
            out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |")
    return "\n".join(out) + "\n"
