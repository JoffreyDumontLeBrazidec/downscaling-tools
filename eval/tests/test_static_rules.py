"""Checks of the whole repository that need no data, no GPU and no anemoi: names and calls (ruff, mypy), YAML, shell
scripts, and every lane, host and event file through its loader."""
import functools
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from eval.config import loader
from manual_inference.prediction.sampler_spec import is_flow_map

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "eval" / "config"
RETIRED = {"_quarantine", "archive", "attic", "manual_inference_legacy_ds", "notebooks", ".git"}
PACKAGES = ("eval", "manual_inference", "interp", "health", "tools", "scripts")
load_lane = functools.lru_cache(None)(loader.load_lane)


def files(*patterns):
    found = [p for x in patterns for p in ROOT.rglob(x) if not RETIRED & set(p.relative_to(ROOT).parts)]
    assert found
    return found


def tool(name, *args):
    """What the tool says; a machine without it skips, GitHub (CI=true) fails."""
    here = Path(sys.executable).parent / name
    exe = str(here) if here.exists() else shutil.which(name)
    if not exe:
        msg = f"{name} is not installed: pip install -r requirements-tests.txt"
        pytest.fail(msg) if os.environ.get("CI") else pytest.skip(msg)
    r = subprocess.run([exe, *args], cwd=ROOT, capture_output=True, text=True, check=False)
    assert r.returncode in (0, 1), r.stdout + r.stderr   # 2: the tool itself failed
    return r.stdout


def test_ruff_finds_nothing():
    out = tool("ruff", "check", "--no-cache", "--output-format", "concise", "--quiet", ".")
    assert not out, out


def test_imports_and_calls_between_our_modules_fit(tmp_path):
    """mypy, of which only three messages count: a name or a module of ours that is gone, a call that no longer fits."""
    out = tool("mypy", "--config-file", "mypy.ini", "--cache-dir", str(tmp_path))
    ours = rf"""Module (?:"[^"]*" )?has no attribute|\[call-arg\]|module named "({'|'.join(PACKAGES)})\b"""
    bad = [x for x in out.splitlines() if re.search(ours, x)]
    assert not bad, "\n".join(bad)


class NoKeyTwice(yaml.SafeLoader):
    """The first value of a key that stands twice in a mapping is lost without a word."""

    def construct_mapping(self, node, deep=False):
        keys = [k.value for k, _ in node.value if k.value != "<<"]
        if len(keys) != len(set(map(str, keys))):
            raise yaml.constructor.ConstructorError(None, None, f"a key stands twice in {sorted(map(str, keys))}", node.start_mark)
        return super().construct_mapping(node, deep)


NoKeyTwice.add_constructor("tag:yaml.org,2002:map", lambda ld, n: ld.construct_mapping(n, deep=True))
NoKeyTwice.add_multi_constructor("", lambda ld, tag, n: None)   # tags of other programs


def test_every_yaml_file_parses_and_holds_no_key_twice():
    bad = []
    for p in files("*.yaml", "*.yml"):
        text = p.read_text(encoding="utf-8")
        if "{{" in text or "{%" in text:   # a template
            continue
        try:
            list(yaml.load_all(text, NoKeyTwice))
        except yaml.YAMLError as err:
            bad.append(f"{p.relative_to(ROOT)}: {err}")
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("kind", ["lane", "host", "event"])
def test_every_config_file_loads(kind, capsys):
    names = sorted(p.stem for p in (CONFIG / f"{kind}s").glob("[!_]*.yaml"))   # _*: written by a ladder run
    assert len(names) > 5
    failed = {}
    for n in names:
        try:
            getattr(loader, f"load_{kind}")(n)
        except Exception as err:   # noqa: BLE001  the list of all of them is the message
            failed[n] = f"{type(err).__name__}: {err}"
    assert not failed, failed
    assert "sampler_overrides" not in capsys.readouterr().err, "a lane drops keys of its base's sampler (5d478ea)"


# The loader merges two levels deep, so a block below that replaces the base's block whole. A lane that forgets this
# runs with the wrong sampler (5d478ea) or the wrong input stream (319339e). These blocks replace it on purpose.
REPLACED = {
    ("o320_o1280_aifs_crps_v2_20250901", "prepare.args"), ("o320_o1280_aifs_humberto", "tc.member_maps.event_dates"),
    ("tc_o320_o1280", "tc.member_maps"), ("tc_o320_o1280_regionalbundle", "tc.member_maps"),
    ("tc_o320_o1280_rb_regions", "regions.interesting"),
}


def _lost(base, lane, path=()):
    for k, v in base.items():
        if k not in lane:
            yield ".".join(path) if path else k
        elif isinstance(v, dict) and isinstance(lane[k], dict):
            yield from _lost(v, lane[k], (*path, k))


def test_no_lane_loses_a_key_of_its_base():
    lost = set()
    for p in sorted((CONFIG / "lanes").glob("[!_]*.yaml")):
        base = yaml.safe_load(p.read_text()).get("base")
        if base:
            lane = load_lane(p.stem)
            jumps = is_flow_map((lane.get("predict") or {}).get("sampler"))   # a flow map takes none of the base's sampler keys
            lost |= {(p.stem, b) for b in _lost(load_lane(base), lane) if not (jumps and b == "predict.sampler")}
    assert not lost - REPLACED, f"restate the whole block of the base, or list it in REPLACED: {sorted(lost - REPLACED)}"
    assert not REPLACED - lost, f"no longer loses keys, take it off REPLACED: {sorted(REPLACED - lost)}"


def test_a_lane_reads_the_input_of_its_base_unless_it_names_one():
    """319339e: the loader rewrites prepml.input at each level, and a third level fell back to another stream."""
    wrong = []
    for p in sorted((CONFIG / "lanes").glob("[!_]*.yaml")):
        raw = yaml.safe_load(p.read_text())
        if "base" in raw and "input" not in (raw.get("prepml") or {}):
            base, lane = ((load_lane(n).get("prepml") or {}).get("input") for n in (raw["base"], p.stem))
            if base != lane:
                wrong.append((p.stem, base, lane))
    assert not wrong, f"state prepml.input again in the lane (lane, base's input, its own): {wrong}"


def test_every_shell_script_parses():
    bad = [r.stderr for f in files("*.sh", "*.sbatch")
           if (r := subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True, check=False)).returncode]
    assert not bad, "\n".join(bad)
