#!/usr/bin/env python3
"""runboard collect: read MLflow file stores on a cluster, print one compact JSON.

Runs ON THE CLUSTER, usually piped over ssh from the Mac:

    ssh ac6-100 'python3 - --host ac /path/to/logs/mlflow /some/base' < collect.py > ac.json.gz

Each positional argument is either an MLflow store (path ends in 'mlflow' or 'mlruns')
or a base dir that is searched for '<...>/logs/mlflow' and '<...>/mlruns' up to
--find-depth levels below it (our runs each write their own <run>/logs/mlflow).

Rules for this file (keep them, agents edit it):
  * Python 3.6 compatible, standard library only (Atos login python3 is 3.6.8).
  * Read only. Writes nothing on the cluster except its cache file (--cache).
  * Output on stdout: gzip-compressed JSON {"host", "collected_at", "runs": [...], "errors": [...]}.

MLflow file-store layout read here:
  <store>/<exp_id>/meta.yaml                      experiment (name)
  <store>/<exp_id>/<run_id>/meta.yaml             run (run_name, status, start_time, end_time)
  <store>/<exp_id>/<run_id>/params/<key...>       one value per file (keys may contain '/')
  <store>/<exp_id>/<run_id>/tags/<key...>
  <store>/<exp_id>/<run_id>/metrics/<key...>      lines "<timestamp_ms> <value> <step>"

Chains: a continuation run carries tag mlflow.parentRunId. Children are merged into
their root run (last writer wins per step), like eval/evaluators/mlflow/_loader.py.

Speed: the cache keeps each run's record with a signature (count and newest mtime of
its metric files). Unchanged runs are not re-read. Leonardo login nodes kill a process
after 600 s of CPU time, so the cache matters there.
"""
import argparse
import concurrent.futures
import glob
import gzip
import json
import os
import re
import sys
import time

STATUS = {"1": "RUNNING", "2": "SCHEDULED", "3": "FINISHED", "4": "FAILED", "5": "KILLED"}

# Metrics kept by default: losses, learning rates, grad norms. Per-variable val
# metrics (val_mse_metric/sfc_10u, ...) are many; add a pattern with --metric to keep them.
DEFAULT_METRIC_PATTERNS = [r"loss", r"^lr", r"grad"]

MAX_POINTS = 400          # each curve is thinned to at most this many points
# Small files are read in parallel: on Atos Lustre one open+read of a tiny file costs ~46 ms,
# and a run has ~800 one-line param files (11 Dec: 31 s per run serial, 0.8 s with 32 threads).
POOL = concurrent.futures.ThreadPoolExecutor(max_workers=32)       # file reads
RUN_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=6)    # runs; separate pool: no deadlock
CACHE_VERSION = 1


# ---------------------------------------------------------------- small readers

def read_meta(path):
    """Minimal 'key: value' YAML reader for MLflow meta.yaml (flat, no nesting needed)."""
    out = {}
    try:
        with open(path) as f:
            for line in f:
                if ":" in line and not line.startswith(" "):
                    k, v = line.split(":", 1)
                    out[k.strip()] = v.strip().strip("'\"")
    except (IOError, OSError):
        pass
    return out


def _read_text(p):
    try:
        with open(p) as f:
            return f.read().strip()
    except (IOError, OSError, UnicodeDecodeError):
        return None


def read_kv_dir(root):
    """params/ or tags/ dir -> {key: value}; nested dirs give keys with '/'. Files read in parallel."""
    if not os.path.isdir(root):
        return {}
    paths = [os.path.join(d, n) for d, _dirs, files in os.walk(root) for n in files]
    vals = POOL.map(_read_text, paths)
    return {os.path.relpath(p, root): v for p, v in zip(paths, vals) if v is not None}


def metric_files(metrics_dir):
    """{metric_key: path}; skips MLflow system metrics."""
    out = {}
    if not os.path.isdir(metrics_dir):
        return out
    for dirpath, dirs, files in os.walk(metrics_dir):
        if dirpath == metrics_dir and "system" in dirs:
            dirs.remove("system")
        for name in files:
            p = os.path.join(dirpath, name)
            out[os.path.relpath(p, metrics_dir)] = p
    return out


def read_metric(path):
    """-> {step: value} (last line wins for a repeated step)."""
    pts = {}
    try:
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 3:
                    try:
                        pts[int(parts[2])] = float(parts[1])
                    except ValueError:
                        pass
    except (IOError, OSError):
        pass
    return pts


def thin(steps, vals, max_points=MAX_POINTS):
    """Keep at most max_points, evenly spaced, always keeping the last point."""
    n = len(steps)
    if n <= max_points:
        return steps, vals
    stride = float(n - 1) / (max_points - 1)
    idx = sorted({int(round(i * stride)) for i in range(max_points)})
    return [steps[i] for i in idx], [vals[i] for i in idx]


def clean(v):
    """JSON has no NaN/inf: map them to None."""
    if v != v or v in (float("inf"), float("-inf")):
        return None
    return v


# ---------------------------------------------------------------- one run

def _mtime(p):
    try:
        return os.stat(p).st_mtime
    except OSError:
        return 0.0


def run_signature(run_dir):
    files = metric_files(os.path.join(run_dir, "metrics"))
    newest = max(POOL.map(_mtime, list(files.values())), default=0.0)
    meta_mtime = _mtime(os.path.join(run_dir, "meta.yaml"))
    return "%d:%.0f:%.0f" % (len(files), newest, meta_mtime), max(newest, meta_mtime)


def read_run(run_dir, keep):
    """Raw record of one MLflow run dir (metrics unthinned, as {key: {step: val}})."""
    meta = read_meta(os.path.join(run_dir, "meta.yaml"))
    tags = read_kv_dir(os.path.join(run_dir, "tags"))
    metrics = {}
    wanted = [(k, p) for k, p in metric_files(os.path.join(run_dir, "metrics")).items() if keep(k)]
    for (key, _p), pts in zip(wanted, POOL.map(read_metric, [p for _k, p in wanted])):
        steps = sorted(pts)
        steps, _ = thin(steps, steps, 2 * MAX_POINTS)       # keeps the cache small
        metrics[key] = {s: pts[s] for s in steps}
    return {
        "run_id": meta.get("run_id") or os.path.basename(run_dir),
        "name": tags.get("mlflow.runName") or meta.get("run_name") or os.path.basename(run_dir),
        "status": STATUS.get(meta.get("status", ""), meta.get("status", "")),
        "start_ms": int(meta.get("start_time") or 0) or None,
        "end_ms": int(meta.get("end_time") or 0) if meta.get("end_time", "null") not in ("", "null") else None,
        "parent": tags.get("mlflow.parentRunId"),
        "lifecycle": meta.get("lifecycle_stage", "active"),
        "params": read_kv_dir(os.path.join(run_dir, "params")),
        "tags": {k: v for k, v in tags.items() if not k.startswith("mlflow.")},
        "metrics": metrics,
    }


# ---------------------------------------------------------------- stores

def find_run_dirs(store):
    """Yield (exp_id, exp_name, run_dir) for every run in an MLflow file store."""
    for exp_dir in sorted(glob.glob(os.path.join(store, "*"))):
        if not os.path.isdir(exp_dir) or os.path.basename(exp_dir) in (".trash", "models"):
            continue
        exp_meta = read_meta(os.path.join(exp_dir, "meta.yaml"))
        exp_name = exp_meta.get("name", os.path.basename(exp_dir))
        for run_dir in sorted(glob.glob(os.path.join(exp_dir, "*"))):
            if os.path.isfile(os.path.join(run_dir, "meta.yaml")):
                yield os.path.basename(exp_dir), exp_name, run_dir


def merge_family(root, children):
    """Merge chain continuations into the root run. Returns the root, modified."""
    for ch in sorted(children, key=lambda r: r["start_ms"] or 0):
        for key, pts in ch["metrics"].items():
            root["metrics"].setdefault(key, {}).update(pts)
        for k, v in ch["params"].items():
            root["params"].setdefault(k, v)
        if ch["end_ms"] and (root["end_ms"] or 0) < ch["end_ms"]:
            root["end_ms"] = ch["end_ms"]
        root["status"] = ch["status"]      # status of the latest segment
    root["segments"] = 1 + len(children)
    return root


def finish(run):
    """Thin curves, add summaries. metrics -> {key: [[steps], [vals]]}."""
    out, summary = {}, {}
    max_step = 0
    for key, pts in run["metrics"].items():
        if not pts:
            continue
        steps = sorted(pts)
        vals = [clean(pts[s]) for s in steps]
        good = [v for v in vals if v is not None]
        if good:
            summary[key] = {"last": good[-1], "min": min(good)}
        max_step = max(max_step, steps[-1])
        out[key] = list(thin(steps, vals))
    run["metrics"] = out
    run["summary"] = summary
    run["max_step"] = max_step
    return run


def n_points(rec):
    return sum(len(p) for p in rec["metrics"].values())


def find_stores(base, depth):
    """MLflow stores below base: <base>/(*/){0..depth}{logs/mlflow,mlruns}."""
    base = base.rstrip("/")
    if os.path.basename(base) in ("mlflow", "mlruns"):
        return [base] if os.path.isdir(base) else []
    out = []
    for d in range(depth + 1):
        mid = "/".join(["*"] * d)
        for tail in ("logs/mlflow", "mlruns"):
            pat = "/".join(x for x in (base, mid, tail) if x)
            out.extend(p for p in glob.glob(pat) if os.path.isdir(p))
    return sorted(set(os.path.realpath(p) for p in out))


def write_cache(cache_path, patterns, old, new):
    """Write old entries updated with new ones (stores not reached this time keep their entries)."""
    try:
        d = os.path.dirname(cache_path)
        if d and not os.path.isdir(d):
            os.makedirs(d)
        merged = dict(old)
        merged.update(new)
        tmp = cache_path + ".tmp"
        with gzip.open(tmp, "wt") as f:
            json.dump({"version": CACHE_VERSION, "patterns": patterns, "runs": merged}, f)
        os.rename(tmp, cache_path)
    except Exception as e:
        return "cache not written: %s" % e
    return None


def collect(stores, host, since_days, patterns, cache_path=None):
    keep_re = [re.compile(p) for p in patterns]

    def keep(key):
        return any(r.search(key) for r in keep_re)

    cutoff_ms = (time.time() - since_days * 86400) * 1000 if since_days else 0
    cache = {}
    if cache_path and os.path.isfile(cache_path):
        try:
            with gzip.open(cache_path, "rt") as f:
                c = json.load(f)
            if c.get("version") == CACHE_VERSION and c.get("patterns") == patterns:
                cache = c.get("runs", {})
        except Exception:  # a broken cache is just rebuilt
            cache = {}

    raw, errors, new_cache = {}, [], {}
    last_write = time.time()
    for store in stores:
        if not os.path.isdir(store):
            errors.append("store not found: %s" % store)
            continue
        def load(item):                         # -> (run_dir, sig, rec) or None when skipped
            exp_id, exp_name, run_dir = item
            sig, newest = run_signature(run_dir)
            if cutoff_ms and newest * 1000 < cutoff_ms:
                return None                     # untouched for since_days: not read at all
            hit = cache.get(run_dir)
            if hit and hit["sig"] == sig:
                return run_dir, sig, hit["rec"], exp_id, exp_name
            rec = read_run(run_dir, keep)
            # JSON keys must be str: steps go back to int on read
            rec["metrics"] = {k: {str(s): v for s, v in p.items()} for k, p in rec["metrics"].items()}
            return run_dir, sig, rec, exp_id, exp_name

        items = list(find_run_dirs(store))
        futures = [RUN_POOL.submit(load, it) for it in items]
        for it, fut in zip(items, futures):
            try:
                res = fut.result()
                if res is None:
                    continue
                run_dir, sig, rec, exp_id, exp_name = res
                new_cache[run_dir] = {"sig": sig, "rec": rec}
                rec = json.loads(json.dumps(rec))          # private copy
                rec["metrics"] = {k: {int(s): v for s, v in p.items()} for k, p in rec["metrics"].items()}
                rec.update({"exp_id": exp_id, "experiment": exp_name, "store": store})
                old = raw.get(rec["run_id"])
                if old is None or n_points(rec) > n_points(old):   # same run copied to two stores
                    raw[rec["run_id"]] = rec
            except Exception as e:  # one bad run must not stop the collect
                errors.append("%s: %s" % (it[2], e))
        # every 30 s (and once more below): a killed collect keeps its progress
        if cache_path and time.time() - last_write > 30:
            last_write = time.time()
            err = write_cache(cache_path, patterns, cache, new_cache)
            if err:
                errors.append(err)

    if cache_path:
        err = write_cache(cache_path, patterns, cache, new_cache)
        if err:
            errors.append(err)

    children = {}
    for r in raw.values():
        if r["parent"] and r["parent"] in raw:
            children.setdefault(r["parent"], []).append(r)
    runs = []
    for r in raw.values():
        if r["parent"] and r["parent"] in raw:
            continue                                       # merged into its root
        if r["lifecycle"] == "deleted":
            continue
        r = merge_family(r, children.get(r["run_id"], []))
        if cutoff_ms and (r["end_ms"] or r["start_ms"] or 0) < cutoff_ms:
            continue
        r = finish(r)
        if not r["metrics"]:
            continue                                       # ghost run, nothing logged
        r["host"] = host
        for k in ("parent", "lifecycle"):
            r.pop(k, None)
        runs.append(r)
    return {"host": host, "collected_at": int(time.time()), "runs": runs, "errors": errors}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stores", nargs="+", help="MLflow stores or base dirs to search (globs allowed)")
    ap.add_argument("--find-depth", type=int, default=4, help="levels searched below a base dir")
    ap.add_argument("--host", required=True, help="cluster label stored on each run")
    ap.add_argument("--since-days", type=float, default=120, help="drop runs older than this (0 = keep all)")
    ap.add_argument("--metric", action="append", default=None,
                    help="regex of metric keys to keep (repeatable); default: loss, ^lr, grad")
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/runboard/collect_cache.json.gz"),
                    help="cache file on the cluster ('' = no cache)")
    ap.add_argument("--out", default="-", help="output file (default stdout), gzip JSON")
    a = ap.parse_args(argv)

    stores, missing = [], []
    for s in a.stores:
        hits = sorted(glob.glob(os.path.expandvars(os.path.expanduser(s))))
        if not hits:
            missing.append(s)
        for h in hits:
            stores.extend(find_stores(h, a.find_depth))
    stores = sorted(set(stores))
    patterns = a.metric or DEFAULT_METRIC_PATTERNS
    data = collect(stores, a.host, a.since_days, patterns, a.cache or None)
    data["errors"] = ["path not found: %s" % m for m in missing] + data["errors"]
    data["stores"] = stores
    blob = gzip.compress(json.dumps(data, separators=(",", ":")).encode())
    if a.out == "-":
        sys.stdout.buffer.write(blob)
    else:
        with open(a.out, "wb") as f:
            f.write(blob)
    sys.stderr.write("runboard collect %s: %d runs, %d errors\n" % (a.host, len(data["runs"]), len(data["errors"])))


if __name__ == "__main__":
    main()
