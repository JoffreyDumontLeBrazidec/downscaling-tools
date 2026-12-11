# runboard — compare training runs from MLflow, fast

A small W&B-style view of our runs: one table of every run on every cluster, sortable and
filterable by any hyperparameter, with val/train curves overlaid on click.

## Use (on the Mac)

```bash
python3 tools/runboard/runboard.py sync          # pull all clusters (ssh), build, open in the browser
python3 tools/runboard/runboard.py sync ac mn5   # only some clusters
python3 tools/runboard/runboard.py               # rebuild and open from the last pull, no network
```

In the page:
- click a row to overlay its curve (up to 8 colours, more runs are grey); click again to remove
- `metric` picks the curve; `smooth` is a debiased EMA like W&B; `log y`; x = step or hours
- filter box: words match name/experiment/host; `training.lr=1e-4`, `lr>5e-5`, `status!=FAILED`
  (a key may be a substring of a param name); terms separated by spaces are ANDed
- `add param column` adds any param; `differing params` adds every param that differs between
  the selected runs; click a header to sort
- the whole view is in the URL hash: bookmark it to keep a comparison

## How it works

| file | role |
|---|---|
| `hosts.json` | per cluster: ssh routes (tried in order), MLflow paths, search depth |
| `collect.py` | runs **on the cluster**, piped over ssh; reads MLflow file stores, merges chain continuations (`mlflow.parentRunId`) into their root run, thins curves to 400 points, prints gzip JSON. Python 3.6, stdlib only. Cache in `~/.cache/runboard/` on the cluster so unchanged runs are not re-read |
| `runboard.py` | Mac side: `sync` (parallel ssh per host, keeps the last good pull in `data/<host>.json.gz`), `build` (inlines data into the page) |
| `viewer.html` | the whole UI (HTML + CSS + JS, Plotly from CDN). Edit this for any UI feature |

Paths in `hosts.json` are either an MLflow store (`.../logs/mlflow`, `.../mlruns`) or a base
dir searched for `<...>/logs/mlflow` up to `find_depth` levels. Runs older than `since_days`
are dropped. Default metrics kept: keys matching `loss`, `^lr`, `grad`; add regexes in a host's
`"metrics": [...]` to keep more (e.g. `"val_mse_metric"` for per-variable val curves).

## Changing it (agents)

- UI feature: edit `viewer.html` only. All state is in the `state` object and saved in the URL hash.
- New cluster or path: edit `hosts.json` only.
- New field per run: add it in `collect.py` `read_run` (keep Python 3.6 syntax), it appears in `DATA.runs`.
- Test: `python -m pytest tools/runboard` (synthetic MLflow store, < 1 s).
- No server, no background process, no polling. Read-only on the clusters except the cache file.
