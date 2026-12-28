"""Checks of the whole repository that need no data, no GPU and no anemoi: ruff (ruff.toml), the rules of static_rules.py,
and every lane, host and event file through its loader. Each stands for past breakages; the rules' own tests put them back."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from eval.config import loader
from eval.tests import static_rules
from manual_inference.prediction.sampler_spec import is_flow_map

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "eval" / "config"
# dead code that cannot be imported (TESTING.md, "What was red"): leaves this list when it goes to the quarantine
KNOWN = ["mechanistic_compare_v1.py"]


def test_ruff_finds_nothing():
    here = Path(sys.executable).parent / "ruff"
    ruff = str(here) if here.exists() else shutil.which("ruff")
    if not ruff:
        pytest.skip("ruff is not installed (pip install ruff): undefined names are not checked")
    r = subprocess.run([ruff, "check", "--no-cache", "--output-format", "concise", "."], cwd=ROOT, capture_output=True,
                       text=True, check=False)
    assert r.returncode == 0, r.stdout + r.stderr


def test_imports_calls_help_texts_and_yaml():
    got = static_rules.findings(ROOT)
    assert not [x for x in got if not any(k in x for k in KNOWN)], "\n".join(got)
    assert all(any(k in x for x in got) for k in KNOWN), "a file on the KNOWN list is clean: take it off"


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
            lane = loader.load_lane(p.stem)
            jumps = is_flow_map((lane.get("predict") or {}).get("sampler"))   # a flow map takes none of the base's sampler keys
            lost |= {(p.stem, b) for b in _lost(loader.load_lane(base), lane) if not (jumps and b == "predict.sampler")}
    assert not lost - REPLACED, f"restate the whole block of the base, or list it in REPLACED: {sorted(lost - REPLACED)}"
    assert not REPLACED - lost, f"no longer loses keys, take it off REPLACED: {sorted(REPLACED - lost)}"


def test_a_lane_reads_the_input_of_its_base_unless_it_names_one():
    """319339e: the loader rewrites prepml.input at each level, and a third level fell back to another stream."""
    wrong = []
    for p in sorted((CONFIG / "lanes").glob("[!_]*.yaml")):
        raw = yaml.safe_load(p.read_text())
        if "base" in raw and "input" not in (raw.get("prepml") or {}):
            base, lane = ((loader.load_lane(n).get("prepml") or {}).get("input") for n in (raw["base"], p.stem))
            if base != lane:
                wrong.append((p.stem, base, lane))
    assert not wrong, f"state prepml.input again in the lane (lane, base's input, its own): {wrong}"


def test_every_shell_script_parses():
    files = [f for end in ("*.sh", "*.sbatch") for f in ROOT.rglob(end) if not {"_quarantine", ".git"} & set(f.parts)]
    assert len(files) > 100
    bad = [r.stderr for f in files if (r := subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True, check=False)).returncode]
    assert not bad, "\n".join(bad)
    # argparse takes a value that begins with a dash for the next option: write --suffix=-test4 (5df6bf8)
    dash = [f"{f.relative_to(ROOT)}: {m}" for f in files for m in re.findall(r"""--[a-z][a-z0-9_-]* ["']-[A-Za-z]\S*""", f.read_text())]
    assert not dash, dash


# one line per kind of breakage: files of a small repository, and the finding that they must give ('' = none)
CASES = {
    "a name that moved": ({"eval/a.py": "from eval.b import gone\n", "eval/b.py": "here = 1\n"}, "eval.b has no gone"),
    "a module that moved": ({"eval/a.py": "import eval.gone\n"}, "no module eval.gone"),
    "a relative import": ({"eval/x/__init__.py": "", "eval/x/a.py": "from .gone import f\n"}, "no module eval.x.gone"),
    "an optional import": ({"eval/a.py": "try:\n    from eval.gone import f\nexcept ImportError:\n    f = None\n"}, ""),
    "an argument the function lacks": ({"eval/a.py": "from eval.b import f\ndef g():\n    f(1, new=2)\n",
                                        "eval/b.py": "def f(x): pass\n"}, "no argument new"),
    "an argument not given": ({"eval/a.py": "from eval import b\nb.f(1)\n", "eval/b.py": "def f(x, y): pass\n"}, "argument y not given"),
    "a local name of the same spelling": ({"eval/a.py": "from eval.b import f\ndef g(f):\n    f(1, 2)\n",
                                           "eval/b.py": "def f(x): pass\n"}, ""),
    "a percent sign in a help text": ({"eval/a.py": "p.add_argument('--x', help='50 % of it')\n"}, "write %%"),
    "a colon in plain text": ({"eval/a.yaml": "description: full year: 2025\n"}, "yaml eval/a.yaml"),
    "a name that a module lacks": ({"eval/a.py": "from eval import b\nb.gone(1)\n", "eval/b.py": "here = 1\n"}, "eval.b has no gone"),
    "one of two imports": ({"eval/a.py": "try:\n    from eval.b import f\nexcept ImportError:\n    from eval.c import f\nf(1, 2)\n",
                            "eval/b.py": "def f(x): pass\n", "eval/c.py": "def f(x, y): pass\n"}, ""),
    "an import bound again": ({"eval/a.py": "from eval.b import f\nf = print\nf(1, 2)\n", "eval/b.py": "def f(x): pass\n"}, ""),
    "a number in a help text": ({"eval/a.py": "p.add_argument('--x', help='%(default).2f of %(default)d')\n"}, ""),
    "a list as a key": ({"eval/a.yaml": "? [1, 2]\n: 3\n"}, "unhashable"),
    "a key twice": ({"eval/a.yaml": "a: 1\nb: 2\na: 3\n"}, "key 'a' twice"),
}


@pytest.mark.parametrize("files,want", CASES.values(), ids=CASES)
def test_the_rules_see_what_they_are_for(tmp_path, files, want):
    for name, text in {"eval/__init__.py": "", **files}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    got = static_rules.findings(tmp_path)
    assert (len(got) == 1 and want in got[0]) if want else not got, got
