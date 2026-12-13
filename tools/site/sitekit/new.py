"""`new`: create a page stub with front matter."""
import datetime as dt
import json
from pathlib import Path


def new_page(docs_dir: Path, rel_path: str, title: str) -> Path:
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".md":
        raise ValueError(f"path must be relative to docs/ and end in .md: {rel_path}")
    dest = docs_dir / rel
    if dest.exists():
        raise FileExistsError(f"{dest} already exists")
    dest.parent.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    dest.write_text(
        f"---\ntitle: {json.dumps(title)}\ndate: {today}\ntags: []\n---\n\n# {title}\n\n"
    )
    return dest
