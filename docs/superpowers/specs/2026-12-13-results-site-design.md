# Results & Docs Site — Design

Date: 2026-12-13
Status: draft, awaiting approval

## 1. The site keeps chosen experiment results in git and documents the repo

Experiment results land in a gitignored `results/` folder inside a worktree and can be lost. The site:

1. Copies a chosen result into a tracked folder, raw data gzipped, and gives it a page.
2. Holds hand-written topic pages (control loops, MLPs on embedded hardware) whose claims link to kept experiments.
3. Is searchable, served locally, and can move to GitHub Pages without restructuring.

## 2. Scope: in, out, and failure conditions

**In scope**
- `./site.sh` at the repo root as the single entry point.
- `keep`: results folder → tracked experiment page with gzipped raw data.
- `new`: stub for a hand-written page.
- `build` / `serve`: local render with full-text search.
- First kept experiment: ESP32 sparse sweep with disturbances (`results/esp32/20261213T051203Z`).

**Out of scope**
- GitHub Pages deployment (keep it possible).
- Changes to the benchmark's report generator.
- Keeping every sweep.

**Counts as failure even if it works**
- A result enters git without an explicit `keep`.
- Built HTML in git.
- More documentation than: home page, experiments index, the kept experiment, one topic page.

## 3. User decisions

- `results/` stays gitignored. Tracking a result is a deliberate `keep`.
- Kept results include raw data, gzipped. Unkept results contribute nothing.
- Generator: ProperDocs (MkDocs-compatible fork).
- Built HTML gitignored; local serving now; GitHub Pages possibly later.
- All page prose: headings state what the section contains; terse, precise wording, no rhetoric.

## 4. Generator options: ProperDocs chosen over a homemade generator or pandoc

- **A. Static-site tool with built-in search — chosen, ProperDocs at the user's request.** Provides navigation, search, theming, GitHub Pages support. `keep` and page generation are custom under every option.
- **B. Homemade Python generator + JS search.** No dependency; we maintain navigation, styling and search.
- **C. Bash + pandoc.** pandoc not installed; search still needs custom JS.

## 5. Layout: `docs/` is the site source, `site/` the ignored build output

```
<properdocs config>               # filename per ProperDocs convention
site.sh
docs/
  index.md                        # what the site is, how to keep a result, how to serve
  experiments/
    index.md                      # generated table of kept experiments
    <slug>/
      index.md                    # generated page (§6)
      report.md                   # benchmark report, unmodified
      meta.json
      latency_model.json
      plots/*.png
      samples.csv.gz
      notes.md                    # optional, hand-written, preserved by re-keep
  guides/                         # hand-written topic pages
  superpowers/                    # specs and plans, excluded from the site
site/                             # build output, gitignored
```

Page-generation helpers live in `tools/site/` and run via `uv`. ProperDocs (and a theme, if needed) is a `docs` dependency group in `pyproject.toml`.

## 6. `./site.sh` commands and the generated experiment page

| Command | Effect |
|---|---|
| `./site.sh keep <results-dir> --slug <slug> [--title "..."]` | Copies the folder to `docs/experiments/<slug>/`, gzips any `*.csv` > 1 MB, writes the page, regenerates the experiments index. Refuses an existing slug without `--force`. Refuses any file > 50 MB after compression (GitHub limit 100 MB). Prints the paths to `git add`; never commits. |
| `./site.sh new <guides/name.md> "<Title>"` | Creates a stub with front matter (title, date, tags). |
| `./site.sh build` | Renders to `site/` in strict mode; broken links fail the build. |
| `./site.sh serve [--port N]` | Local live-reload server. |

Generated page `docs/experiments/<slug>/index.md`:
- Front matter: title, date, tags.
- Provenance from `meta.json`: board, chip, CPU clock, compiler, flags, fixture hash, git commit, run id, profile, only-isolation, sample counts, reproducing command, original results path.
- Links to `samples.csv.gz`, `meta.json`, `latency_model.json`.
- Report body from `report.md`, plots rendering.
- `notes.md` under "Notes", if present. `keep --force` regenerates everything except `notes.md`.

The generator is generic: any folder with `report.md` and optional `meta.json` works. Benchmark-specific fields are used when present, skipped when absent.

## 7. Initial content: home page, one kept experiment, one topic page

- `docs/index.md`: purpose, `keep` usage, `serve` usage. Under 200 words.
- `docs/experiments/esp32-mlp-sparse-2026-12-13/` from `results/esp32/20261213T051203Z` (raw ≈ 15 MB gzipped).
- `docs/guides/mlp-on-microcontrollers.md`: ESP32 findings, each linked to the kept experiment, numbers taken from its report:
  - weights above the 32 KiB flash cache run up to 24× slower from flash than from RAM;
  - int8 (portable) is 1.3–2.9× slower than float32 when both fit in RAM (2.7–2.9× with ReLU only); it is the only way to fit 2×256 in RAM;
  - activation choice changes float32 cost up to 2.25×, int8 in RAM about 0.1% (4.7% from flash at 2×128);
  - each same-core interrupt costs 3.7–3.8 µs beyond its handler (RAM / under-cache configs); other-core interrupts cost ≤2%;
  - safe loop rates at 50% headroom per network and configuration.

## 8. Acceptance checks

- `./site.sh keep results/esp32/20261213T051203Z --slug esp32-mlp-sparse-2026-12-13` creates the tracked folder and page; `git status` shows only new `docs/` files; nothing under `results/` is tracked.
- `./site.sh build` passes strict mode.
- `./site.sh serve` shows home, experiments index, the experiment page with plots and working raw-data links; searching "flash cache" or "esp32" finds the pages.
- `site/` is gitignored; `docs/superpowers/` is absent from the site.
- `keep --force` leaves `notes.md` intact.

## 9. Facts verified and calls made after the builder review

- **Results folder contents** (`results/esp32/20261213T051203Z`): `report.md`, `meta.json`, `latency_model.json`, `samples.csv`, `plots/*.png`. `report.md` links images as `plots/<name>.png`; copying the folder intact keeps them valid. No link rewriting. No total size budget; the user decides per `keep`.
- **meta.json fields**: `run_id, board, profile, only_isolation, fixture_hash, status, started_utc, finished_utc, git, device, tools, config, budget, notes, runs, nofit, unsupported, failed, accuracy, probes, sessions`. Provenance shows the fields present. Reproducing command, mlpbench results only: `uv run mlpbench sweep --board <board> [--<profile>] [--only-isolation]`. Tags: `board`, `profile`, `chip` (from `device`), `experiment: mlp-bench` when `runs` exists.
- **ProperDocs gaps**: no include mechanism → copy the report body into the page. No tags support → tags stay in front matter. No searchable build at all → stop and ask the user; do not switch to MkDocs.
- **`docs/superpowers/`** stays and is excluded. If ProperDocs cannot exclude it, use `docs/site/` as the source folder and record that.
- **Links**: relative only; `site_url` unset until Pages hosting is decided.

## 10. Builder's choices

- ProperDocs config filename and theme, verified against its docs.
- Include mechanism vs copying for `report.md`.
- Tag listing, if the theme supports one.
