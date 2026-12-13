# Results & Docs Site Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A ProperDocs site in `docs/`, driven by `./site.sh`, that keeps chosen experiment results (raw data gzipped) as tracked pages and hosts hand-written topic pages.

**Architecture:** ProperDocs renders `docs/` to `site/` (gitignored). `./site.sh` is a thin bash wrapper over ProperDocs and a small Python package `tools/site/sitekit` (run via `uv`) that copies a results folder into `docs/experiments/<slug>/`, gzips large CSVs, and generates the experiment page and experiments index.

**Tech Stack:** ProperDocs (dependency group `docs`), Python 3.14 + uv, pytest, bash.

**Spec:** `docs/superpowers/specs/2026-12-13-results-site-design.md`

## Global Constraints

- Nothing under `results/` becomes tracked; `keep` never runs `git add` or `git commit`.
- Built output `site/` is gitignored.
- `docs/superpowers/` is excluded from the site.
- `keep` gzips every `*.csv` > 1 MB (1,048,576 B) to `*.csv.gz` and removes the uncompressed copy; refuses any copied file > 50 MB (52,428,800 B) after compression; refuses an existing slug unless `--force`; `--force` preserves `notes.md`.
- Slugs: lowercase `[a-z0-9-]+`.
- Links relative only; `site_url` unset.
- `./site.sh build` runs ProperDocs in strict mode.
- If ProperDocs cannot produce a searchable build, stop and report BLOCKED; never substitute MkDocs.
- All page prose: headings state what the section contains; terse, precise wording, no rhetoric. Use the `writing-prose-like-a-human-for-agents:writing-prose-like-a-human` skill for any prose page.

## Review Focus

1. **Running `keep` from a different working directory** — `./site.sh` must resolve the repo root itself (`git rev-parse --show-toplevel` or script dir) so paths work from anywhere. Pinned in Task 2 (`test_keep_cli_from_other_cwd`).
2. **Results folder without `meta.json`** — page still generates with "no metadata" provenance. Pinned in Task 2 (`test_keep_without_meta`).
3. **Interrupted `keep`** (crash mid-copy) — must not leave a half-populated slug that a re-run refuses; copy into a temp dir under `docs/experiments/` then rename. Pinned in Task 2 (`test_keep_is_atomic`).
4. **Slug collision with `--force`** — removes stale files from the previous keep except `notes.md`. Pinned in Task 2 (`test_force_replaces_but_keeps_notes`).
5. **ProperDocs not installed** — `./site.sh build` prints how to install (`uv sync --group docs`) instead of a stack trace. Pinned in Task 1 (manual check step).

---

### Task 1: ProperDocs config, home page, `site.sh build|serve`

**Files:**
- Create: ProperDocs config at repo root (filename per its docs), `site.sh` (executable), `docs/index.md`
- Modify: `pyproject.toml` (dependency group `docs`), `.gitignore` (`/site/`)

**Interfaces:**
- Produces: `./site.sh build` → `site/`; `./site.sh serve [--port N]`; usage text on `./site.sh` with no args. Later tasks add `keep` and `new` as subcommands dispatching to `uv run python -m sitekit <cmd> ...`.

- [ ] **Step 1:** Read ProperDocs docs (PyPI page https://pypi.org/project/properdocs/ and its linked documentation) to confirm: config filename, built-in search plugin, available themes (built-in or MkDocs-compatible such as `material`), `exclude_docs` (or equivalent), strict mode flag, `serve` command. Record findings in a comment at the top of the config file. If no searchable build is possible, report BLOCKED.
- [ ] **Step 2:** Add `[dependency-groups] docs = ["properdocs==<pinned>", <theme if needed>]`; run `uv sync --group docs`.
- [ ] **Step 3:** Write the config: `site_name: RoboTools`, `docs_dir: docs`, exclusion of `superpowers/`, search enabled, theme chosen in Step 1, nav: Home, Experiments, Guides (sections may be auto-generated if the theme supports it).
- [ ] **Step 4:** Write `docs/index.md` (under 200 words): what the site holds, `./site.sh keep` usage, `./site.sh serve` usage.
- [ ] **Step 5:** Write `site.sh`: `set -euo pipefail`; resolve repo root from the script's own location; subcommands `build` (strict) and `serve` (pass `--dev-addr 127.0.0.1:${PORT:-8000}` or equivalent); if ProperDocs is not importable, print `run: uv sync --group docs` and exit 1; unknown subcommand prints usage and exits 2.
- [ ] **Step 6:** Verify: `./site.sh build` exits 0; `test ! -e site/superpowers`; `git check-ignore site/` succeeds; `cd /tmp && <repo>/site.sh build` also works.
- [ ] **Step 7:** Commit: `feat(site): ProperDocs config, home page and site.sh build/serve`.

---

### Task 2: `keep` and `new` (sitekit package)

**Files:**
- Create: `tools/site/sitekit/__init__.py`, `tools/site/sitekit/__main__.py`, `tools/site/sitekit/keep.py`, `tools/site/sitekit/page.py`, `tools/site/sitekit/new.py`, `tools/site/tests/test_keep.py`, `tools/site/tests/test_new.py`
- Modify: `pyproject.toml` (wheel packages += `tools/site/sitekit`; pytest testpaths += `tools/site/tests`), `site.sh` (add `keep`, `new`)

**Interfaces:**
- Produces:
  - `keep(results_dir: Path, slug: str, docs_dir: Path, title: str | None = None, force: bool = False, max_bytes: int = 52_428_800, gzip_over: int = 1_048_576) -> list[Path]` — returns paths written (for the user's `git add`). Raises `KeepError` with a one-line message on refusal.
  - `render_experiment_page(dest: Path, meta: dict | None, title: str, slug: str) -> str` (page markdown).
  - `render_experiments_index(docs_dir: Path) -> str` — table: date, title (link), board, profile, run id; newest first.
  - `new_page(docs_dir: Path, rel_path: str, title: str) -> Path`.
  - CLI: `python -m sitekit keep <results-dir> --slug S [--title T] [--force]`, `python -m sitekit new <rel-path> "<Title>"`.

Page contents per spec §6 and §9: front matter (title, date = `started_utc` date or today, tags); provenance list from the meta fields present (board, chip/device, cpu_hz, compiler, flags, fixture_hash, git commit, run_id, profile, only_isolation, sample counts summed from `runs[].n` if present, reproducing command for mlpbench results, original results path); raw-data links; report body (include mechanism if Task 1 found one, else copied below a horizontal rule, with its top-level `#` heading demoted); `notes.md` under `## Notes` if present.

- [ ] **Step 1: Write failing tests** (use `tmp_path` fixtures with a fake results dir: `report.md` linking `plots/a.png`, `plots/a.png`, `meta.json` with the spec §9 fields, `samples.csv` of 2 MB):
  - `test_keep_copies_and_gzips`: `samples.csv.gz` exists, `samples.csv` absent in dest, gunzip equals source bytes; `plots/a.png` copied; source untouched.
  - `test_keep_refuses_existing_slug`: second keep raises `KeepError` mentioning `--force`.
  - `test_force_replaces_but_keeps_notes`: dest has `notes.md` and a stale `old.txt`; `force=True` → `notes.md` unchanged, `old.txt` gone.
  - `test_keep_refuses_oversize`: with `max_bytes=1000` → `KeepError`, dest slug absent.
  - `test_keep_is_atomic`: monkeypatch the copy to raise midway → no `docs/experiments/<slug>` left.
  - `test_keep_without_meta`: no `meta.json` → page generated, contains "No metadata".
  - `test_page_provenance`: page contains board, fixture hash, run id, `uv run mlpbench sweep --board esp32 --sparse`, and links `samples.csv.gz`, `meta.json`, `latency_model.json` (when present).
  - `test_index_lists_experiments_newest_first`: two keeps with different `started_utc` → index table order.
  - `test_bad_slug_rejected`: `"Bad Slug"` → `KeepError`.
  - `test_keep_cli_from_other_cwd`: run `site.sh keep` via `subprocess` from `tmp_path` cwd against a temp docs dir (allow a `SITE_DOCS_DIR` env override for tests) → exit 0.
  - `test_new_page_stub`: creates `guides/x.md` with front matter title and date; refuses to overwrite.
- [ ] **Step 2:** Run `uv run pytest tools/site/tests -q` → FAIL (import errors).
- [ ] **Step 3:** Implement. Copy into `docs/experiments/.tmp-<slug>-<pid>/`, then `os.replace`/rename into place (for `--force`: move `notes.md` across, remove old dir, rename new). Print the `git add` paths and a size summary.
- [ ] **Step 4:** Run `uv run pytest -q` → all pass; `./site.sh build` still passes.
- [ ] **Step 5:** Commit: `feat(site): keep and new commands`.

---

### Task 3: Keep the ESP32 sweep and write the topic page

**Files:**
- Create (via `keep`): `docs/experiments/esp32-mlp-sparse-2026-12-13/**`, `docs/experiments/index.md`
- Create: `docs/guides/mlp-on-microcontrollers.md`

- [ ] **Step 1:** Run `./site.sh keep results/esp32/20261213T051203Z --slug esp32-mlp-sparse-2026-12-13 --title "ESP32 MLP forward-pass latency, sparse sweep with interrupts"`. Expect `samples.csv.gz` ≈ 15 MB and no file > 50 MB.
- [ ] **Step 2:** Write `docs/guides/mlp-on-microcontrollers.md` with the writing-prose skill. One section per finding, heading states the finding, body gives the numbers and links the experiment page. Findings and numbers must come from `docs/experiments/esp32-mlp-sparse-2026-12-13/report.md` (recompute from `samples.csv.gz` if a number isn't in the report):
  1. Flash-resident weights above the 32 KB flash cache run up to ~24× slower than from RAM (2×128 f32: ~11.2 ms flash vs ~0.47 ms RAM); 2×64 f32 runs the same from either.
  2. Portable int8 is 2.7–2.9× slower than float32 in RAM on the ESP32; it is the only way to hold 2×256 in RAM (4.17 ms vs ~41 ms f32 from flash).
  3. Activation changes float32 cost up to ~2.2× (ReLU → tanh at 2×64); int8 cost is activation-independent (LUT).
  4. Same-core interrupts cost ≈5 µs each beyond the handler: 10 kHz × 5 µs → 1.10×, 50 kHz × 1 µs → 1.31×; other-core interrupts ≤1.02×; slowdown scales the whole distribution, not the tail.
  5. Safe loop rates at 50% headroom on p99.9: table per network/kernel/placement (from the report's `max_safe_hz`).
  Add a one-line scope note: ESP32-D0WD-V3 @ 240 MHz, timed code in IRAM, libm in flash, `-O2`.
- [ ] **Step 3:** `./site.sh build` passes strict; serve briefly (`./site.sh serve --port 8765` in background, `curl -s localhost:8765/` returns 200, `curl` the experiment page, `samples.csv.gz` link returns 200, search index file contains "flash"), then stop the server.
- [ ] **Step 4:** `git status --short` shows only `docs/` additions; no `results/` or `site/` paths.
- [ ] **Step 5:** Commit: `docs(site): keep ESP32 sparse sweep and add MLP-on-MCU guide`.
