# RoboTools

Results and guides for the RoboTools repository. Search is in the header.

## Site sections: experiments and guides

- **Experiments**: one page per kept run, with its report, plots and notes.
- **Guides**: topic pages whose claims link to kept experiments.

## Keeping a run

Raw output lives in `results/`, which git ignores. To publish a run to this site:

```
./site.sh keep <results-dir> --slug <slug> [--title "..."] [--force]
```

The slug is lowercase letters, digits and hyphens. `keep` copies the run into the docs tree. CSVs over 1 MB are gzipped, files over 50 MB are refused, and `keep` never commits.

## Viewing the site

```
./site.sh serve            # http://127.0.0.1:8000
PORT=8080 ./site.sh serve  # another port
./site.sh build            # strict build into site/
```
