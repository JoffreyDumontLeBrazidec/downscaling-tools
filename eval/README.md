# Eval

Evaluation utilities that consume `predictions_YYYYMMDD_stepNNN.nc` files produced
by `eval.predict.main` or by the unified CLI.

## Canonical CLI: `eval.cli`

The unified CLI is the **required** interface for all evaluation operations:

```bash
python -m eval.cli <subcommand> [args]
```

### Commands

`python -m eval.cli --help` lists the commands in groups; `python -m eval.cli <command>
--help` gives the flags of one. The code is the package `eval/cli/`, one module per
command.

| Group | Commands |
|---|---|
| discovery | `list`, `describe <evaluator>` |
| pipeline | `run`, `predict`, `prepare`, `evaluate`, `judge`, `scoreboard` |
| comparison | `evolution` |
| tropical cyclone tracks | `tctracker`, `tccompare` |
| observations | `obs fetch`, `obs fetch-tc`, `obs fetch-imerg`, `obs compare` |
| figures | `zoom_maps`, `spectra` (the standard spectra quick look: `python -m eval.cli spectra <read or predictions> --out DIR [--steps 24 48 72]`) |
| maintenance | `prepml-cleanup`, `config` |
| retired | `membermaps` (renamed `zoom_maps`), `report`, `videogen`: each prints where the tool went and exits with status 1 |

`judge` runs the run-judging protocol (docs `skills/downscaling-evaluation/references/
run-judging-protocol.md`) on a run and its reference and writes `read.md`, the `## Run read:`
section that docs `scripts/check_run_read.py` checks:

```bash
python -m eval.cli judge --lane o320_o1280 --host jupiter \
    --run h9dm_nm50=<run>/predictions --reference h9dm_100k=<ref>/predictions \
    --output-dir <read_dir> --weights "EMA-10000 / EMA-10000"
```

### How long it took, and using the CPUs you asked for (16 Dec 2026)

- Every `eval.cli` run that lasts 2 s or more logs a table at exit: stage (evaluator or suite page), seconds, peak
  memory. `EVAL_TIMINGS=/path/timings.jsonl` appends one JSON line per process (command, argv, host, commit, Slurm
  job, stages), so a whole read can share one file. `suite` also writes the seconds per page into `SUITE.md` and
  `suite_manifest.json`. Quote these when you size a job (`eval/shared/timing.py`).
- Station scoring (`obs score`, evaluator `obs_points`) used one core whatever the job asked for: 600 global 9 km
  files took 15 h on 1 of 8 CPUs (Atos job 38733006). `obs score --workers N` (or `workers: N` in the evaluator
  block, or `EVAL_OBS_WORKERS=N|auto`) scores N start dates at a time. The output files are byte-identical to
  `--workers 1` (tested); memory is one file's fields per process. Do not split a read into slice jobs by hand.

### Before quoting a score (audit of 5 Nov 2026)

Every `eval.cli evaluate` run writes `evaluators/provenance.md`: for each scorer, the verifying field, how
the model ensemble was built, the kind of every competitor row, the area-weight form, the spread form, the
domain bounds and the date spacing, with the warnings that belong next to the numbers. Quote a score with
those six facts (docs `epics/misc/20261105_score_and_eval_computation_audit.md`, standing rule 34(e)):

- **Verifying field.** `obs_points`, `obs_imerg` and `tc_obs` score against observations and are the
  headline. `probabilistic`, `surface` and `spread_proxy` score against the forecast target (`y`, the
  control member) and are diagnostics; `judge` labels its score table "vs the forecast target (not
  observations)".
- **Ensemble construction.** A model ensemble is one generative draw per input ensemble member (owner's
  rule of 4 Nov 2026). Files with M draws from one input (same `source_bundle` for every member, or an
  `x_interp` whose members are identical) are reported as "single-input draws" and warned about; their mean,
  spread and CRPS are a diagnostic, not the model ensemble's.
- **Competitor rows.** The input and the truth are scored as ensembles when the files carry their members
  (`x_interp_members` / `y_members`, or a member axis on `x_interp` / `y`); otherwise they are single fields
  whose "fair CRPS" is the MAE of one field: compare those with the ensemble mean only.
- **Area weights.** Gridded means weight each point by cos(lat) x the longitude spacing of its ring
  (`surface.core.compute._point_area_weights`, PR #16). cos(lat) per point on O320/O1280/O2560 points gave
  35-45 N 46 % of the Europe weight instead of 37 %, and the tropics 47 % of the global weight instead of 34 %.
  Scores computed before 5 Nov 2026 carry the old form; do not mix them with new ones.
- **Spread form.** `spread` is the mean member SD; `spread_rms` the root of the pooled mean variance; the
  corrected spread/skill uses `spread_rms` and sqrt((M+1)/M). Name the one you quote.
- **Domains and dates.** Three "Europe" boxes exist (gridded 35-75 N 25 W-45 E; stations 35-75 N 12.5 W-42.5 E;
  obs_imerg 35-60 N 12.5 W-40 E): give the bounds. Consecutive dates are flagged; their SE over dates is optimistic.

### Scores against observations (`obs`, `obs_points`, `tc_obs`, `obs_imerg`)

Observation references are fetched once on Atos into small cache directories (CSV plus a JSON
manifest), copied to the cluster that holds the predictions, and read by diagnostic evaluators. Ensemble
scores are the headline everywhere (fair CRPS, corrected spread/skill, rank histograms, fair twCRPS and
fair Brier for precipitation); input, truth and HRES are scored on the same samples and labelled
"single field"; deterministic scores stay as extra CSV columns.

```bash
# Atos, module python3 (vtb is not in the eval venv); reads only, never writes to FDB
module load python3 vtb ecmwf-toolbox; export TMPDIR=<a folder you own>
python3 -m eval.cli obs fetch --dates 20230101,20230111 --leads 12,24,36,48,60,72 \
    --vars 2t,10ff,msl,tp --tp-periods 12,24 --seeps --box 9,71,-81,41 --out <station cache>
# any cluster, eval venv: station scores of one run, then two runs paired by date
python -m eval.cli evaluate --lane o320_o1280_e2_tp --host jupiter --only obs_points \
    --predictions-dir <dir with every lead> --run-label CA300 --output-dir <run dir>
python -m eval.cli obs compare --a <run A>/evaluators/obs_points --b <run B>/evaluators/obs_points --out <dir>
```

`tc_obs` reads `tc_structure`'s `cases.csv` and compares each storm case with the IBTrACS best track and
the operational HRES and ENS trackers; its cache comes from `obs fetch-tc` on Atos. The anemoi IBTrACS
zarr has no wind; when a local NOAA IBTrACS CSV is given (`--noaa-csv`), the best-track wind is the 10-minute
equivalent USA_WIND x 0.93 (1-minute to 10-minute at sea, WMO guidance), or WMO_WIND where USA_WIND is
missing, and the `wind_src` column says which. The lane key `tc_obs.noaa_csv` reads the CSV at run time; the
radius of maximum wind is then also compared with USA_RMW:

```bash
python3 -m eval.cli obs fetch-tc --storms franklin=4648,idalia=4654,lee=4660,margot=4661,nigel=4662,philippe=4667,tammy=4679 \
    --dates 20230822,20230829,20230909,20230919,20230930,20231021 --out <tc cache>
python -m eval.cli evaluate --lane o320_o1280_e2_tp --host jupiter --only tc_obs \
    --predictions-dir <dir> --run-label CA300 --output-dir <run dir>
```

`obs_imerg` scores the 12 h tp ensemble against IMERG Final V07B on the same O1280 points (no
interpolation; default regions within 25-60 N). Its input is one netCDF cut made on Atos:

```bash
python3 -m eval.cli obs fetch-imerg --dates <YYYYMMDD,...> --leads 12,24,36,48,60,72 --out <imerg_e2_tp12.nc>
python -m eval.cli evaluate --lane o320_o1280_e2_tp --host jupiter --only obs_imerg \
    --predictions-dir <dir> --run-label CA300 --output-dir <run dir>
```

The lane keys are documented in each evaluator's docstring (`python -m eval.cli describe obs_points`).
With 24 h tp and the SEEPS climatology in the cache (`--tp-periods 12,24 --seeps`), `obs_points` also
scores 24 h SEEPS per member (quaver's climatology and categories), averaged over members. `obs_points` reproduces the A0 kit (`kits/20261102-obs-a0/score_a0.py`) exactly on real data: on the 30
seed-locked dates of 2023 the CA300 and DB300 summaries (1,302 rows) and the DB300-CA300 paired table equal
the kit's `out_v2` files with a maximum difference of 0 (recorded check, Jupiter:
`/e/data1/jureap-data/ecmwf/users/jdumont/agent-work/20261102-obs-eval/accept_stage1.txt`). The unit test
`test_matches_the_a0_kit` repeats the comparison of the formulas on random data.

`--opt BLOCK.KEY=VALUE` (on `evaluate`, `run`, `predict` and `judge`) sets one key of a lane
block for one call, for example `--opt shape.box=north_atlantic`.

Start with discovery. `python -m eval.cli list` prints every evaluator with the
question it answers, whether it feeds the scoreboard, and the host it needs;
`python -m eval.cli describe tc` explains one (method, inputs, outputs, the lane keys it
reads, an example command). Both are generated from the registry and the evaluator
packages.

### ECMWF tctracker expver archives + month-scale track comparison

Use python -m eval.cli tctracker when the source is a PrepML/FDB expver rather than local NetCDF predictions. It writes basin-track tars, manifests, structural verification, parsed tidy track tables (`parsed/`), and Atlantic track summaries. With `--track-sources model,ctrl=<expver>,target,input` the same tracker settings also run over the lane's references (target = operational ENFO, input = operational EEFO, both derived from the lane `prepml` blocks) so every track set shares ONE support; reference tars are cached under `<scratch>/eval/tcrefs/` and reused across campaigns. `--months 202509` expands to daily dates, and rd expvers get a warn-only per-(date,member) FDB completeness preflight.

Compare the resulting track sets with `python -m eval.cli tccompare --sources model=<expver>,ctrl=<expver>,target=od:enfo:0001,input=od:eefo:0001 --months ... --dates <pinned window>` — it emits `tc_tracks_metrics.json` plus the figure suite (track maps, density vs target, intensity log-PDF + ratio, counts, step intensity, case panels). Pin `--dates` to the intersection of complete dates when sources have unequal coverage. This is the month-scale diagnostic panel; TC verdicts stay with the box-based raw-extremes `tc` evaluator.

Full operational runbook (read before tracker work): /home/ecm5702/dev/docs/epics/completed_epics/tc_track/TCTRACKER_EVAL_CLI.md.

Verified j761 inspection command:

    python -m eval.cli tctracker --lane o96_o320_unified_full --host atos_ac --expver j761 --output-dir /home/ecm5702/scratch/eval/o96_o320/tctracker/j761 --verify-only

**Full pipeline** (predict + evaluate + scoreboard):
```bash
python -m eval.cli run \
    --lane o96_o320 \
    --checkpoint /path/to/checkpoint \
    --host atos_ac
```

**Evaluate existing predictions**:
```bash
python -m eval.cli evaluate \
    --predictions-dir /path/to/predictions/ \
    --lane o96_o320 \
    --checkpoint /path/to/checkpoint
```

**Run a single evaluator**:
```bash
python -m eval.cli evaluate \
    --predictions-dir /path/to/predictions/ \
    --lane o96_o320 --only surface
```

**Generate scoreboard from completed evaluation**:
```bash
python -m eval.cli scoreboard \
    --eval-dir /path/to/eval/output/ \
    --lane o96_o320
```

**Local spread/CRPS diagnostics**:
```bash
python -m eval.cli evaluate \
    --predictions-dir /path/to/predictions/ \
    --lane o96_o320 --only probabilistic
```

The `probabilistic` evaluator reads local `predictions_YYYYMMDD_stepNNN.nc` files directly and writes `scores_by_lead.csv`, `summary_by_lead.csv`, `metrics.json`, and `plots/probabilistic_scores.pdf` under `evaluators/probabilistic/`. It computes CRPS, fair CRPS, spread, and ensemble-mean RMSE by lead time, variable, and domain without writing forecasts or scores to FDB. Quaver comparison curves can be overlaid from an exported local CSV, but quaver is not part of the evaluator runtime. Its figure is drawn by the same shared function as the quaver evaluator's (see Plot style below).

To compare the local summary with a quaver-exported CSV using the same `step,weather_state,domain,metric` keys:

```bash
python -m eval.jobs.compare_probabilistic_reference \
    --local-summary /path/to/evaluators/probabilistic/summary_by_lead.csv \
    --reference-summary /path/to/quaver_reference.csv \
    --out-dir /path/to/comparison/
```

For quaver references that already exist in the score DB, export a CSV first:

```bash
module load quaver
export TMPDIR=/path/to/scratch/tmp
quaver eval/jobs/scripts/export_quaver_probabilistic_reference.py \
    --out-csv /path/to/quaver_reference.csv
```

Validation caveat: quaver surface scores are station-observation/FDB-backed, while the local evaluator scores gridded `y` embedded in prediction NetCDFs. Numeric parity therefore requires the same forecast, target, domain, variables, and member set. If quaver has no rows for the ML expver, the comparison can still overlay available ENFO/EEFO reference curves, but it is not model-vs-model parity.

Use `--dry-run` on any subcommand to print the resolved config as JSON.

Use `--include-diagnostics` to run the lane's diagnostics group in addition to defaults.

### Fast regional TC harness: `tc_o320_o1280`

`tc_o320_o1280` is a fast local harness for the `o320 -> o1280` / `30 km -> 9 km` TC-extremes problem. It is intentionally not a public scoreboard lane. Use it to iterate cheaply on sampler, checkpoint, graph-cut, and inference choices over the Franklin+Idalia local box, then confirm promising changes with the standard global `o320_o1280` lane before making ranked or public claims.

Data flow stays bundle-based: rebuild truth-aware NetCDF bundles into `<RUN_ROOT>/bundles_with_y`, then run prediction from those bundles. Do not switch this first-pass harness to zarr. Raw GRIBs are only the upstream source for `eval.cli prepare`; zarr remains a training/archive/data-prep surface unless a future task explicitly proves the bundle route cannot cover the selected TC events.

The lane uses `predict.local_scope` with a bbox over lat `10..40`, lon `-100..-58`, `cut_graph: true`, and `num_gpus_per_model: 1`. TC stats are anchored to embedded `target O1280` bundle truth because `/home/ecm5702/perm/reference/o320_o1280/tc` currently contains no retrieved reference GRIBs.

## Pipeline Generation

The code is in `eval/jobs/`; `eval/jobs/README.md` says what each file there is.

Generate HPC sbatch chains with SLURM dependency chaining:

```bash
python -m eval.jobs.pipeline \
    --lane o96_o320 --host atos_ac \
    --checkpoint /path/to/checkpoint \
    --output-dir /path/to/pipeline/scripts/
```

This produces `01_predict.sbatch`, `02_eval_*.sbatch`, `03_scoreboard.sbatch`, and a `submit_pipeline.sh` launcher with `--dependency=afterok` chaining.

## Evaluator Architecture

Evaluators live in `eval/evaluators/<name>/`. The one list of evaluators is
`eval/evaluators/registry.py`: it gives every evaluator a group (`scored`,
`standard`, `diagnostic` or `retired`), says whether it feeds the scoreboard, and
states in one sentence what question it answers. `eval.cli` and the scoreboard
aggregator derive their evaluator lists from it.

- A lane's `default` group holds only scored and standard evaluators; diagnostic
  evaluators go in its `diagnostics` group or are asked for with `--only`.
- A retired evaluator named with `--only` makes the CLI print its replacement and
  exit with status 1. A retired name left in a lane group is skipped with a
  warning. Retired packages live, unimportable, under `eval/_quarantine/<date>/`.

Every evaluator package exports `EVALUATOR_SPEC` (`name`, `requires`, `outputs` and
optional `deliverables`), `run()`, `score()` and `plot()`, in exactly the form written
down in `evaluators/base.py`. An evaluator with nothing to score or plot uses the
adapters `no_score` and `no_plot` from that file. `tests/test_evaluator_contract.py`
checks all of them.

Lane configuration: `eval/config/lanes/<lane>.yaml`
Host configuration: `eval/config/hosts/<host>.yaml`

### TC raw extremes

The `tc` evaluator follows the raw-extremes contract of 2026-06-21: for each event it
emits four physical quantities, in hPa and m/s, for the model and for each reference
present in the same stats file (OPER analysis, ENFO, EEFO) and nothing derived from
them. There is no score, no ratio and no anchor. The verdict is read by eye on one
support.

| metric | meaning |
|---|---|
| `tc_<event>_mslp_min` | lowest sea-level pressure of the model |
| `tc_<event>_mslp_p001` | 0.01 percentile of sea-level pressure |
| `tc_<event>_wind_max` | highest 10 m wind |
| `tc_<event>_wind_p9999` | 99.99 percentile of the 10 m wind |
| `tc_<event>_<source>_<quantity>` | the same four for `oper`, `enfo` or `eefo` |

The percentile fields `mslp_p001` (0.01 percentile) and `wind_p9999` (99.99 percentile)
were added to `extreme_tail_table` alongside the existing `mslp_p1`/`p01`/`min` and
`wind_p99`/`p999`/`max` — every TC eval run produces them by default. For stats JSONs
generated before the change, run the one-shot backfill:

```
python -m eval.jobs.backfill_tc_extreme_percentiles --lane o96_o320
# Use --check-only first to see what's missing.
# Idempotent and atomic per file.
```

`eval.cli scoreboard` (generic CSV) surfaces the columns automatically once the
underlying stats JSONs have the fields. (The custom
`generate_enfo_o320_scoreboard` job was quarantined on 2026-09-28.)

## Where the code of an evaluator lives

Each evaluator package keeps its contract files (`runner.py`, `scorer.py`, `plotter.py`) at the
top and its computation in `core/`, with its tests in `tests/`; see `ARCHITECTURE.md`, section 2,
for the rules and for the short list of imports between evaluators. Code that several
evaluators use is in `eval/shared/`. Analysis code without a live evaluator is in
`eval/tools/<name>/`, one folder each: `sigma_evaluator`, `obs_crps`,
`plot_intermediate`, `weight_diagnostics`, `spectra_analysis`, and the older `parity`. Prefer
the `python -m eval.cli` commands to running modules of `core/` directly. A few modules have a command line of their own, such as
`python -m eval.evaluators.tc.core.workflows`. (`videogen` and the HTML `report` were retired on
2026-09-29; their code is in `eval/_quarantine/20260929/`.)

Until 2026-09-29 this code lived in `eval/_backends/`. Only 15 forwarding modules remain there,
for callers outside the repository, and `eval/_backends/README.md` lists them. Old import
paths of the older layout (`eval.tc.*`, `eval.spectra.*`, and so on) fail immediately, on
purpose.

## Plot style (`eval/plotting/`)

Every figure the framework draws uses one house style, defined in `eval/plotting/` (importing it changes no global Matplotlib setting; figures are drawn inside `with eval_style():`).

- **Roles** (`roles.py`): truth is black, solid and thick; the model is red (`#d62728`), solid; the driving input is blue (`#1f77b4`), dashed; a baseline is dark grey, dash-dot; every other anchor curve takes a distinct muted colour and dash from `REFERENCE_STYLES`. Several checkpoints or arms in one figure use `sequence_style(i)`, an Okabe-Ito based colour-blind-safe sequence that avoids the role colours. Better/worse is blue/orange, never red/green.
- **Variables** (`variables.py`): one table gives each variable its display name, unit, native-to-display conversion (msl and sp in hPa, z in dam, temperatures in K, wind in m s-1, tp in mm), a perceptually uniform field colour map, and an error colour map (`RdBu_r`, `BrBG` for precipitation) that is always centred on zero.
- **Wording and labels** (`labels.py`): one wording for axes (`AXIS`) and `readable_label()` to turn raw keys such as `od_enfo_0001` or `eval_inputs` into legend text.
- **Maps** (`maps.py`): the single projection rule, coastlines, borders, labelled grid lines, and shared colour scales per row.
- **Saving** (`style.py`): `save_figure()` writes a PNG (150 dpi) and a PDF; `FigureBook` writes a multi-page PDF with optional per-page PNGs.
- **Probabilistic scores** (`probabilistic.py`): `plot_probabilistic_scores(curves, source, out)` draws the one probabilistic figure used by both the local `probabilistic` evaluator and `quaver`.

## Notebooks
- `eval/notebooks/00_eval_overview.ipynb`
- `eval/notebooks/01_unified_runner.ipynb`
- `eval/notebooks/02_intermediate_plots.ipynb`
- `eval/notebooks/03_region_plotting.ipynb`
- `eval/notebooks/04_sigma_evaluator.ipynb`
- `eval/notebooks/05_quaver.ipynb`
- `eval/notebooks/06_spectra.ipynb`
- `eval/notebooks/07_tc.ipynb`

## Prediction Generation

The `eval/predict/` package provides modular prediction generation from input bundles,
replacing the monolithic `generate_predictions_25_files.py`:

```bash
python -m eval.predict.main \
  --input-root /path/to/bundles \
  --out-dir /path/to/output \
  --name-ckpt /path/to/checkpoint.ckpt \
  --dates 20230826,20230827,20230828,20230829,20230830 \
  --steps 24,48,72,96,120 \
  --members 1,2,3,4,5,6,7,8,9,10
```

See [`eval/predict/README.md`](predict/README.md) for full documentation.

## Archive (`eval/archive/`)

Frozen legacy scripts and one old template. Not used in live workflows, but not dead:
`eval/tools/weight_diagnostics/mechanistic_compare_v1.py`, `eval/tests/test_eval_run.py`
and a few tests in `eval/jobs/tests/` still import from it. Code retired on purpose goes
to `eval/_quarantine/<date>/` instead (see the README there).


## Retiring a lane

Lanes are cheap to keep and expensive to delete wrongly. `base:` inheritance means a lane
nobody runs may still be somebody's parent, and a running SLURM job may name a lane that
appears nowhere in this repo.

Before deleting a lane, **all four** must hold:

1. **No survivor inherits from it** - no remaining `eval/config/lanes/*.yaml` has `base: <name>`.
2. **No ladder profile targets it** - check `lane:` in `eval/config/ladder/*.yaml`.
3. **No queued or running job names it** - check `squeue`, resolve each `Command=` script, and
   look for `--lane <name>`. This is the check people skip, and the one that breaks live
   campaigns.
4. **No open epic note names it** - search the `in-progress` notes under `~/dev/docs`.

Then, and only then:

```bash
git rm eval/config/lanes/<name>.yaml
```

`git rm`, never `rm` - git history is the archive. To recover:

```bash
git show <deletion-commit>^:eval/config/lanes/<name>.yaml > eval/config/lanes/<name>.yaml
```

A campaign's arms are retired once the campaign is scored: the scoreboard row plus git
history is the record.

Afterwards, confirm the surviving set still loads and that the failure list did not grow:

```bash
env -u PYTHONPATH ~/dev/.ds-260612/bin/python -c "
import glob, os, sys; sys.path.insert(0, '.')
from eval.config.loader import load_lane
bad = []
for p in sorted(glob.glob('eval/config/lanes/*.yaml')):
    n = os.path.basename(p)[:-5]
    try: load_lane(n)
    except Exception as e: bad.append((n, type(e).__name__))
print('fail=%d' % len(bad)); [print(' ', b) for b in bad]"
```

A **new** name in that list means you deleted somebody's `base:`.

## Retired evaluators

`leadtime`, which was complete but never wired in or validated, was retired on
2026-09-28 together with `spectra`, `spectra_ecmwf`, `sigma`, `obs_crps`,
`mechanistic`, `intermediate` and `interp`. Their code is kept, unimportable, under
`eval/_quarantine/20260928/` (see the README there), and
`eval/evaluators/registry.py` names what replaces each one. Wiring one back in is
a change that ships with a validation run, not a one-line registry edit.

