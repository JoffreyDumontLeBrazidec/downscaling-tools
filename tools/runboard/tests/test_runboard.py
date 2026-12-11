"""Tests for tools/runboard on a synthetic MLflow file store (CPU, < 1 s)."""
import gzip
import importlib.util
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location("runboard_" + name, HERE / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


collect = _load("collect")
runboard = _load("runboard")


def _run(store, exp, rid, name, metrics, params=None, parent=None, status=3, start=None):
    d = store / exp / rid
    (d / "tags").mkdir(parents=True)
    start = start or int(time.time() * 1000)
    (d / "meta.yaml").write_text(
        "run_id: %s\nrun_name: %s\nstatus: %d\nstart_time: %d\nend_time: %d\nlifecycle_stage: active\n"
        % (rid, name, status, start, start + 3600_000))
    (d / "tags" / "mlflow.runName").write_text(name)
    if parent:
        (d / "tags" / "mlflow.parentRunId").write_text(parent)
    for k, v in (params or {}).items():
        p = d / "params" / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(v))
    for k, pts in metrics.items():
        p = d / "metrics" / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join("%d %r %d\n" % (start + s, v, s) for s, v in pts))


def _store(tmp_path):
    store = tmp_path / "base" / "runA" / "logs" / "mlflow"
    (store / "111").mkdir(parents=True)
    (store / "111" / "meta.yaml").write_text("name: fs242\nexperiment_id: '111'\n")
    _run(store, "111", "r1", "fs242_lr1e4",
         {"val_loss_epoch": [(100, 1.0), (200, 0.8)], "train_loss_step": [(s, 2.0 - s / 1e4) for s in range(0, 5000)],
          "val_mse_metric/sfc_10u/1": [(100, 0.5)], "system/gpu": [(1, 1.0)]},
         params={"training.lr": "1e-4", "model.num_channels": "512"})
    _run(store, "111", "r1b", "fs242_lr1e4", {"val_loss_epoch": [(200, 0.7), (300, 0.6)]}, parent="r1")
    _run(store, "111", "r2", "fs242_lr5e5", {"val_loss_epoch": [(100, 1.1), (200, float("nan"))]},
         params={"training.lr": "5e-5"}, status=4)
    _run(store, "111", "old", "ancient", {"val_loss_epoch": [(1, 1.0)]}, start=1_000_000)
    return store


def test_collect_merges_chains_thins_and_filters(tmp_path):
    _store(tmp_path)
    data = collect.collect(collect.find_stores(str(tmp_path / "base"), 3), "ac", 30,
                           collect.DEFAULT_METRIC_PATTERNS, str(tmp_path / "cache.json.gz"))
    runs = {r["run_id"]: r for r in data["runs"]}
    assert set(runs) == {"r1", "r2"}                      # child merged, old run dropped
    r1 = runs["r1"]
    assert r1["segments"] == 2 and r1["experiment"] == "fs242"
    assert r1["metrics"]["val_loss_epoch"] == [[100, 200, 300], [1.0, 0.7, 0.6]]   # child wins on step 200
    assert len(r1["metrics"]["train_loss_step"][0]) <= collect.MAX_POINTS
    assert r1["metrics"]["train_loss_step"][0][-1] == 4999                         # last point kept
    assert "val_mse_metric/sfc_10u/1" not in r1["metrics"]                         # not in default patterns
    assert not any(k.startswith("system") for k in r1["metrics"])
    assert r1["params"]["training.lr"] == "1e-4"
    assert runs["r2"]["status"] == "FAILED" and runs["r2"]["summary"]["val_loss_epoch"]["min"] == 1.1
    json.dumps(data, allow_nan=False)                                             # NaN cleaned


def test_cache_reuse_gives_same_result(tmp_path):
    _store(tmp_path)
    stores = collect.find_stores(str(tmp_path / "base"), 3)
    args = (stores, "ac", 30, collect.DEFAULT_METRIC_PATTERNS, str(tmp_path / "c.json.gz"))
    a = collect.collect(*args)
    b = collect.collect(*args)
    for d in (a, b):
        d.pop("collected_at")
    assert a == b


def test_cli_and_build(tmp_path):
    _store(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    collect.main([str(tmp_path / "base"), "--host", "ac", "--since-days", "30", "--cache", "",
                  "--metric", "loss", "--metric", "val_mse", "--out", str(data_dir / "ac.json.gz")])
    with gzip.open(data_dir / "ac.json.gz", "rt") as f:
        d = json.load(f)
    assert "val_mse_metric/sfc_10u/1" in d["runs"][0]["metrics"] or "val_mse_metric/sfc_10u/1" in d["runs"][1]["metrics"]
    out = runboard.build(str(data_dir), str(tmp_path / "rb.html"))
    page = Path(out).read_text()
    assert "__RUNBOARD_DATA__" not in page and "fs242_lr5e5" in page


def test_remote_command_shape():
    cmd = runboard.remote_command("mn5", {"paths": ["/a", "$HOME"], "find_depth": 3}, 60)
    assert cmd == "python3 - --host mn5 --since-days 60 --find-depth 3 /a $HOME"
