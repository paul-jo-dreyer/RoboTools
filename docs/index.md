# RoboTools

Results and guides for the RoboTools repository. Search is in the header.

## Contents

- **Experiments**: one page per kept run, with its report, plots and notes.
- **Guides**: how-to pages for the tools in this repository.

## Keeping a run

Raw output lives in `results/`, which git ignores. To publish a run to this site:

```
./site.sh keep <results-dir> <slug>
```

The slug is lowercase letters, digits and hyphens. `keep` copies the run into the docs tree and gzips CSV files over 1 MB. It does not run `git add` or `git commit`.

## Viewing the site

```
./site.sh serve            # http://127.0.0.1:8000
PORT=8080 ./site.sh serve  # another port
./site.sh build            # strict build into site/
```
