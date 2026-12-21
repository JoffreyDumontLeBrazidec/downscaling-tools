#!/usr/bin/env python3
"""Global 36 -> 9 km member read on dates OUTSIDE the training stores, for the extremes set XSET-1 (16 Nov 2026).

Derived from agent-work/20261104-ens-member-gl512/kit/gl512_predict_members.py (docs support 20261104_ens_member_gl512; the
trainer build, strict EMA load, GlobalNoise, rule-31 seeds, PW_SCHED / PW_SAMPLER and the rank checks are copied verbatim).
What differs, because the 2024-2025 dates have no row in the global stores:
  * in_lres of draw k = operational eefo pf k+1 of XSET_IN/<date>.zarr (xset_build_in.py: the 70 variables and point order
    of the global in_lres store), laid out by member_in exactly as the dataset lays out its own rows;
  * in_hres = the 6 constant fields of the dataset's anchor row + the 5 time forcings computed at date + lead with the
    earthkit formulas (make_forcing_rows.py, which reproduced 180 stored rows with max |diff| 0.0);
  * nothing is read from the dataset per case. Once per job the anchor case (ANCHOR, default 20230101:24, split test) proves
    the two paths: the control row through member_in equals the dataset's in_lres sample, the raw in_hres row through
    hres_in equals the dataset's in_hres sample, and the forcings computed for the anchor equal its stored row (torch.equal);
  * the draws are written only on the evaluation points of the template file XSET_TEMPLATE/predictions_<date>_step<LLL>.nc
    (the ENS9 row of xset_rows_date.py), whose y, native x, imerg_tp12 and coordinates are copied; the template's
    point_index must address the same latitudes and longitudes in this model's output grid;
  * global tail histograms of the 10 draws (xset_common.tail_histograms) go to XSET_HIST/<LABEL>_<date>_step<LLL>.npz.
MODE=test (the gate before any row): one 2023 case of MEMBER_IN_STORE (the 4 Nov member store) is drawn through THIS path
(computed forcings, no dataset sample in the batch) and y_pred must equal TEST_REF bit for bit on the E2 box for the first
MEMBERS members; prints XSET_TEST_PASS and writes OUTDIR/XSET_TEST_PASS.

Env: MODE (predict | test), CKPT_STEP, RUN_DIR, CFG_DIR, CFG_NAME, EXPECT_CODE, MODEL_LABEL, ROW_LABEL, EMA_TAG, OUTDIR, CASES
("YYYYMMDD:lead,..."), MEMBERS (10), PART, XSET_IN, XSET_TEMPLATE, XSET_HIST, ANCHOR; test: MEMBER_IN_STORE, TEST_REF.
Optional: EMA_FILE, RAW_FILE (explicit export files), EXTRA_OVERRIDES (hydra, ";"-separated), XSET_SCHED_JSON,
XSET_SAMPLER_JSON, XSET_SANITY=strict. The outputs are taken BY NAME (10u 10v 2t msl tp): a model with more outputs
(12 with z_500 and t_850) is read unchanged; its noise tensor has another shape, so its draws are not noise-paired
with a 10-output row even under the same seeds.
Nothing here trains, writes a checkpoint or touches a chain.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xset_common import SAVE_VARS, tail_histograms, wrap180, write_row_file  # noqa: E402

LOG = logging.getLogger("xset_predict")
DEV = "/e/home/jusers/dumontlebrazidec1/jupiter/dev"
RUN_DIR = os.environ.get("RUN_DIR", "/e/data1/jureap-data/ecmwf/users/jdumont/outputs/checkpoint_nm50_global/db_global_512_300k")
EXPECT_CODE = os.environ.get("EXPECT_CODE", "db_global_20261027/code/anemoi-core")
MODEL_LABEL = os.environ.get("MODEL_LABEL", "db_global_512_300k")
CFG_DIR = os.environ.get("CFG_DIR", f"{DEV}/db_global_20261027/configs")
CFG_NAME = os.environ.get("CFG_NAME", "db_global_512_300k")
SEED_BASE = 1234
SEED_FORMULA = "numpy SeedSequence([base, yyyymmdd, lead_h, member]).generate_state(1, uint32)"
TIME_VARS = ("cos_julian_day", "sin_julian_day", "cos_local_time", "sin_local_time", "insolation")
BOX = (10.0, 70.0, -80.0, 40.0)   # MODE=test only: the E2 crop of the reference file


def derive_draw_seed(base, date, lead, member):
    """Sampler seed for one draw. date as yyyymmdd int, lead in hours, member 0-based."""
    return int(np.random.SeedSequence([int(base), int(date), int(lead), int(member)]).generate_state(1, dtype=np.uint32)[0])


def case_seeds(hdate: str, lead: int, n: int) -> list[int]:
    """Rule 31: one seed per (date, lead, member), identical across arms and case lists."""
    return [derive_draw_seed(SEED_BASE, int(hdate), int(lead), m) for m in range(n)]


PW_SCHED = {
    "schedule_type": "experimental_piecewise", "num_steps": 30, "sigma_max": 100000.0,
    "sigma_transition": 10.0, "sigma_min": 0.03, "high_schedule_type": "exponential",
    "low_schedule_type": "karras", "num_steps_high": 10, "num_steps_low": 20, "rho": 7.0,
}
PW_SAMPLER = {"sampler": "heun", "S_churn": 0.0, "S_min": 0.75, "S_max": 100000.0, "S_noise": 1.05}
# SAMPLER_MODE=det (17 Nov 2026, regression baseline of the paper): a model trained with training_approach deterministic
# (sigma fixed at 5e5) is read with ONE denoiser call at sigma 5e5: linear schedule [5e5, 1e-12], Heun's second call is
# skipped because sigma_next <= eps_prec (1e-10), and y = y_init + (1e-12 - 5e5) (y_init - D) / 5e5 = D up to 2e-18 y_init.
# The unit noise fed to that call still comes from the rule-31 seed of the draw (the MSE optimum ignores it).
DET_SCHED = {"schedule_type": "linear", "num_steps": 2, "sigma_max": 500000.0, "sigma_min": 1e-12}
DET_SAMPLER = {"sampler": "heun", "S_churn": 0.0}
if os.environ.get("SAMPLER_MODE", "edm") == "det":
    PW_SCHED, PW_SAMPLER = DET_SCHED, DET_SAMPLER
elif os.environ.get("SAMPLER_MODE", "edm") != "edm":
    raise SystemExit(f"unknown SAMPLER_MODE {os.environ.get('SAMPLER_MODE')!r} (edm | det)")
# A row may carry another sampler (row definition, xset_define_row.sh): the whole dictionary is replaced, never merged,
# and what was used is written in every file (attribute "sampler"). Unset = the standard above, to the letter.
if os.environ.get("XSET_SCHED_JSON"):
    PW_SCHED = json.loads(os.environ["XSET_SCHED_JSON"])
if os.environ.get("XSET_SAMPLER_JSON"):
    PW_SAMPLER = json.loads(os.environ["XSET_SAMPLER_JSON"])
# Sanity of a draw against the 9 km control at the evaluation points: RMS difference per variable (two forecasts of the
# same weather differ by 1-3 K, 1-4 m/s, 1-6 hPa there) and the ratio of mean rain. Logged always; fatal with
# XSET_SANITY=strict (the smoke of a new model), where it catches a wrong normalisation, unit or variable order.
SANITY_RMS = {"2t": 6.0, "10u": 8.0, "10v": 8.0, "msl": 2000.0}
SANITY_TP_RATIO = (0.33, 3.0)


def sanity(yp, y, states):
    """yp (members, points, vars), y (points, vars) -> (dict of numbers, list of violated bounds)."""
    out, bad = {}, []
    for j, v in enumerate(states):
        ok = np.isfinite(y[:, j])
        if not ok.any():
            continue
        a, b = yp[:, ok, j].astype(np.float64), y[ok, j].astype(np.float64)
        if v == "tp":
            r = float(a.mean() / max(float(b.mean()), 1e-12))
            out["tp_mean_ratio"] = round(r, 3)
            if not SANITY_TP_RATIO[0] <= r <= SANITY_TP_RATIO[1]:
                bad.append(f"tp mean ratio {r:.3g}")
        else:
            r = float(np.sqrt(((a - b[None]) ** 2).mean()))
            out[f"{v}_rms"] = round(r, 3)
            if v in SANITY_RMS and r > SANITY_RMS[v]:
                bad.append(f"{v} rms {r:.3g} > {SANITY_RMS[v]}")
    return out, bad


def one_file(pattern: str, what: str) -> str:
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise SystemExit(f"FATAL: {len(hits)} {what} files match {pattern}")
    return hits[0]


def ema_file(step: int) -> str:
    if os.environ.get("EMA_FILE"):
        return os.environ["EMA_FILE"]
    return one_file(f"{RUN_DIR}/*/inference-{os.environ.get('EMA_TAG', 'ema2000')}-anemoi-by_step-epoch_*-step_{step:06d}.ckpt", "EMA")


def raw_file(step: int) -> str:
    if os.environ.get("RAW_FILE"):
        return os.environ["RAW_FILE"]
    return one_file(f"{RUN_DIR}/*/anemoi-by_step-epoch_*-step_{step:06d}.ckpt", "raw by-step")


def register_probe_samplers(ds) -> list[str]:
    """Opt-in sampler pieces for few-call probes (ledger 298, 21 Dec 2026). Registered into the runtime's own registries
    (``ds`` = anemoi.models.samplers.diffusion_samplers) only when a row's JSON names them; the pinned code tree is not
    touched and the default sampler path is unchanged.
      schedule_type "custom": explicit "sigmas" list (strictly decreasing, > 0); the terminal zero is appended.
      sampler "heun_euler_high": EDM Heun, except steps whose start sigma >= "euler_from_sigma" take the Euler update
        only (one call). Euler on a VE ODE step = DDIM, exact for a constant denoiser at any sigma ratio; Heun's
        trapezoid adds 0.5 (r - 1) (D_next - D_cur) for a ratio r = sigma_cur / sigma_next. Churn must be off."""
    import math
    import torch
    added = []
    if "sigmas" in PW_SCHED and PW_SCHED.get("schedule_type") != "custom":
        raise SystemExit("FATAL: 'sigmas' given but schedule_type is not 'custom'")
    if "euler_from_sigma" in PW_SAMPLER and PW_SAMPLER.get("sampler") != "heun_euler_high":
        raise SystemExit("FATAL: 'euler_from_sigma' given but sampler is not 'heun_euler_high'")
    if PW_SCHED.get("schedule_type") == "custom":
        class CustomSigmaScheduler(ds.NoiseScheduler):
            def __init__(self, sigmas, sigma_max=None, sigma_min=None, num_steps=None, **kwargs):
                sig = [float(v) for v in sigmas]
                if len(sig) < 2 or any(not math.isfinite(v) or v <= 0 for v in sig) or any(b >= a for a, b in zip(sig, sig[1:])):
                    raise ValueError(f"custom sigmas must be > 0 and strictly decreasing, got {sig}")
                super().__init__(sig[0], sig[-1], len(sig))
                self.sig = sig

            def get_schedule(self, device=None, dtype_compute=torch.float64, **kwargs):
                return torch.tensor(self.sig + [0.0], device=device, dtype=dtype_compute)

        ds.NOISE_SCHEDULERS["custom"] = CustomSigmaScheduler
        added.append("custom")
    if PW_SAMPLER.get("sampler") == "heun_euler_high":
        class HeunEulerHighSampler(ds.EDMHeunSampler):
            def __init__(self, euler_from_sigma, **kwargs):
                super().__init__(**kwargs)
                self.euler_from_sigma = float(euler_from_sigma)
                if self.S_churn != 0.0:
                    raise ValueError("heun_euler_high needs S_churn 0")

            def sample(self, x, y, sigmas, denoising_fn, model_comm_group=None, grid_shard_sizes=None, **kwargs):
                if kwargs.get("S_churn", 0.0) != 0.0:
                    raise ValueError("heun_euler_high needs S_churn 0")
                dtype = kwargs.get("dtype", self.dtype)
                eps = kwargs.get("eps_prec", self.eps_prec)
                b, t, e = next(iter(y.values())).shape[:3]
                n_e = int((sigmas[:-1] >= self.euler_from_sigma).sum())
                n_h = len(sigmas) - 1 - n_e
                LOG.info("PROBE_SPLIT euler steps %d, heun steps %d, denoiser calls %d", n_e, n_h,
                         n_e + 2 * n_h - int(n_h > 0 and float(sigmas[-1]) == 0.0))
                k = 0
                while k < len(sigmas) - 1 and sigmas[k] >= self.euler_from_sigma:
                    s, sn = sigmas[k], sigmas[k + 1]
                    y = {n: v.to(dtype) for n, v in y.items()}
                    se = s.view(1, 1, 1, 1, 1).expand(b, t, e, 1, 1).to(dtype)
                    D = denoising_fn(x, y, {n: se for n in y}, model_comm_group, grid_shard_sizes)
                    y = {n: (y[n] + (sn - s) * ((y[n] - D[n].to(dtype)) / (s + eps))).to(dtype) for n in y}
                    k += 1
                if k == len(sigmas) - 1:
                    return y
                return super().sample(x, y, sigmas[k:], denoising_fn, model_comm_group=model_comm_group,
                                      grid_shard_sizes=grid_shard_sizes, **kwargs)

        ds.DIFFUSION_SAMPLERS["heun_euler_high"] = HeunEulerHighSampler
        added.append("heun_euler_high")
    return added


def init_distributed(use_cuda: bool):
    """One model_comm_group over the job's SLURM tasks (None for one task)."""
    world_size = int(os.environ.get("SLURM_NTASKS", "1")) if use_cuda else 1
    rank = int(os.environ.get("SLURM_PROCID", "0")) if use_cuda else 0
    local_rank = int(os.environ.get("SLURM_LOCALID", "0")) if use_cuda else 0
    if world_size == 1:
        return None, 0, 0, 1
    import torch.distributed as dist
    os.environ.setdefault("MASTER_PORT", "29591")
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://", world_size=world_size, rank=rank)
    return dist.new_group(ranks=list(range(world_size))), rank, local_rank, world_size


class GlobalNoise:
    """While active, a 5-D torch.randn whose grid axis (-2) has this rank's shard size draws the FULL global field
    (n_grid points) and returns this rank's contiguous slice (torch.split order of shard_tensor). Records the float64
    sum and sum of squares of each full field drawn."""

    def __init__(self, n_grid: int, world: int, rank: int):
        from anemoi.models.distributed.balanced_partition import get_balanced_partition_sizes
        self.n_grid, self.world, self.rank = n_grid, world, rank
        self.sizes = list(get_balanced_partition_sizes(n_grid, world))
        self.off = int(sum(self.sizes[:rank]))
        self.full, self.other = [], 0

    def _randn(self, *size, **kw):
        shp = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else tuple(size)
        if self.world > 1 and len(shp) == 5 and int(shp[-2]) == self.sizes[self.rank]:
            z = self._orig(shp[:-2] + (self.n_grid,) + shp[-1:], **kw)
            zd = z.double()
            self.full.append((float(zd.sum().item()), float((zd * zd).sum().item())))
            return z.narrow(-2, self.off, int(shp[-2])).contiguous()
        self.other += 1
        return self._orig(*size, **kw)

    def __enter__(self):
        self.full, self.other = [], 0
        self._orig = torch.randn
        torch.randn = self._randn
        return self

    def __exit__(self, *exc):
        torch.randn = self._orig
        return False


def resolve_rows(reader, lead: int):
    """All (index, hindcast date 'YYYYMMDD', fake date) rows of the split at one lead, through the fake-hindcast map."""
    ds = reader.data
    for _ in range(32):
        try:
            ds.fake_hindcasts
            break
        except AttributeError:
            ds = ds.forward
    else:
        raise SystemExit("FATAL: no fake_hindcasts mapping under the reader")
    rows = []
    for i, d in enumerate(np.asarray(reader.dates)):
        _, hd, st = ds.fake_date_to_date_step(d)
        if int(st) == lead:
            rows.append((i, str(np.datetime64(hd, "D")).replace("-", ""), str(np.datetime64(d, "s"))))
    return rows


def time_forcings(valid, lat, lon):
    """The five time-dependent in_hres fields at one valid time (formulas of earthkit.data.sources.forcings, as
    make_forcing_rows.py of the 4 Nov member kit)."""
    from earthkit.meteo.solar import cos_solar_zenith_angle
    d = valid - dt.datetime(valid.year, 1, 1)
    jd = (d.days + d.seconds / 86400.0) / 365.25 * np.pi * 2
    s = valid - dt.datetime(valid.year, valid.month, valid.day)
    lt = ((lon / 360.0 * 24.0 + (s.days + s.seconds / 86400.0) * 24) % 24) / 24 * np.pi * 2
    return dict(cos_julian_day=np.full(lat.shape, np.cos(jd)), sin_julian_day=np.full(lat.shape, np.sin(jd)),
                cos_local_time=np.cos(lt), sin_local_time=np.sin(lt),
                insolation=np.asarray(cos_solar_zenith_angle(valid, lat, lon)).ravel())


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s %(message)s", stream=sys.stdout)
    mode = os.environ.get("MODE", "predict")
    assert mode in ("test", "predict"), mode
    step = int(os.environ["CKPT_STEP"])
    ema, raw = ema_file(step), raw_file(step)
    outdir = Path(os.environ["OUTDIR"])
    row_label = os.environ.get("ROW_LABEL", outdir.name)
    cases = [(c.split(":")[0], int(c.split(":")[1])) for c in os.environ.get("CASES", "").split(",") if c.strip()]
    n_mem = int(os.environ.get("MEMBERS", "10"))
    anchor_date, anchor_lead = os.environ.get("ANCHOR", "20230101:24").split(":")
    anchor_lead = int(anchor_lead)
    torch.set_float32_matmul_precision("high")
    mcg, rank, local_rank, world = init_distributed(True)
    is_main = rank == 0
    if is_main:
        outdir.mkdir(parents=True, exist_ok=True)
    LOG.info("MODE %s step %d ema %s raw %s %d cases %s members %d label %s row %s code %s rank %d of %d", mode, step, ema, raw,
             len(cases), cases[:3], n_mem, MODEL_LABEL, row_label, EXPECT_CODE, rank, world)
    LOG.info("SEED base %d; check derive_draw_seed(1234, 20230101, 12, 0..1) = %s", SEED_BASE,
             [derive_draw_seed(1234, 20230101, 12, m) for m in (0, 1)])
    LOG.info("PW_SCHED %s", json.dumps(PW_SCHED))
    LOG.info("PW_SAMPLER %s", json.dumps(PW_SAMPLER))
    import anemoi.datasets, anemoi.models, anemoi.training  # noqa: E401
    LOG.info("anemoi.datasets from %s; anemoi.models from %s; anemoi.training from %s", anemoi.datasets.__file__,
             anemoi.models.__file__, anemoi.training.__file__)
    assert f"/{EXPECT_CODE}/" in anemoi.models.__file__, anemoi.models.__file__
    assert f"/{EXPECT_CODE}/" in anemoi.training.__file__, anemoi.training.__file__
    from anemoi.models.samplers import diffusion_samplers as _ds
    _probe = register_probe_samplers(_ds)
    if _probe:
        LOG.info("PROBE_SAMPLERS registered %s", _probe)

    import hashlib
    import zarr
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from anemoi.datasets import open_dataset
    from anemoi.training.train.train import AnemoiTrainer
    overrides = [
        "config_validation=False", "diagnostics.log.mlflow.enabled=False", "diagnostics.log.tensorboard.enabled=False",
        "diagnostics.log.wandb.enabled=False", "diagnostics.enable_checkpointing=False",
        f"system.input.warm_start={raw}", "training.load_weights_only=True", "training.transfer_learning=False",
        "training.run_id=null", "training.fork_run_id=null", "training.ema.enabled=false",
        "system.hardware.num_gpus_per_model=1", "system.hardware.num_nodes=1", "system.hardware.num_gpus_per_node=1",
        "dataloader.read_group_size=1",
    ] + [o for o in os.environ.get("EXTRA_OVERRIDES", "").split(";") if o.strip()]
    cfg_file = Path(CFG_DIR) / f"{CFG_NAME}.yaml"
    LOG.info("config %s sha256 %s overrides %s", cfg_file, hashlib.sha256(cfg_file.read_bytes()).hexdigest(), overrides)
    with initialize_config_dir(version_base=None, config_dir=CFG_DIR):
        cfg = compose(config_name=CFG_NAME, overrides=overrides)

    class DiagTrainer(AnemoiTrainer):
        @property
        def profiler(self):  # noqa: D102
            return None

    t0 = time.time()
    trainer = DiagTrainer(cfg)
    trainer.__dict__["initial_seed"] = int(os.environ.get("ANEMOI_BASE_SEED", "756"))
    dm = trainer.datamodule
    lm = trainer.model
    device = torch.device(f"cuda:{local_rank}")
    LOG.info("trainer built from the raw warm start %s in %.0fs", raw, time.time() - t0)

    obj = torch.load(ema, map_location="cpu", weights_only=False)
    sd = obj.state_dict() if hasattr(obj, "state_dict") else obj["state_dict"]
    missing, unexpected = lm.model.load_state_dict(sd, strict=False)
    LOG.info("EMA load: %d missing %s, %d unexpected %s", len(missing), list(missing), len(unexpected), list(unexpected))
    bad = [k for k in missing if not ("node_attributes" in k and "latlons" in k)]
    if bad or unexpected:
        raise SystemExit(f"FATAL: EMA state dict mismatch: missing {bad[:5]} unexpected {list(unexpected)[:5]}")
    del obj, sd
    # ---- autoguidance (20 Nov 2026, off unless the row definition carries XSET_AG_FILE): D' = D + (w - 1) (D - D_weak),
    # D_weak = the SAME network with the EMA weights of an earlier step of the SAME run, w per output variable.
    ag = None
    if os.environ.get("XSET_AG_FILE"):
        import copy
        ag_file = os.environ["XSET_AG_FILE"]
        ag_w = float(os.environ.get("XSET_AG_W", "1.0"))
        ag_map = json.loads(os.environ.get("XSET_AG_WMAP") or "{}")
        if not all(math.isfinite(float(x)) and 0.0 <= float(x) <= 3.0 for x in [ag_w, *ag_map.values()]):
            raise SystemExit(f"FATAL: autoguidance weights out of [0, 3]: {ag_w} {ag_map}")
        weak = copy.deepcopy(lm.model)
        wobj = torch.load(ag_file, map_location="cpu", weights_only=False)
        wsd = wobj.state_dict() if hasattr(wobj, "state_dict") else wobj["state_dict"]
        wmiss, wunexp = weak.load_state_dict(wsd, strict=False)
        wbad = [k for k in wmiss if not ("node_attributes" in k and "latlons" in k)]
        if wbad or wunexp:
            raise SystemExit(f"FATAL: autoguidance weak state dict mismatch: missing {wbad[:5]} unexpected {list(wunexp)[:5]}")
        del wobj, wsd
        weak.to(device); weak.eval()
        for p_ in weak.parameters():
            p_.requires_grad_(False)
        wfp = sum(float(p.double().sum().item()) for i, (_, p) in enumerate(sorted(weak.state_dict().items()))
                  if torch.is_tensor(p) and p.is_floating_point() and i % 37 == 0)
        ag = dict(file=ag_file, w=ag_w, map=ag_map, weak=weak, fingerprint=wfp)
    lm.to(device); lm.eval()
    lm.model_comm_group = mcg
    lm.grid_shard_sizes = {}
    fp = sum(float(p.double().sum().item()) for i, (_, p) in enumerate(sorted(lm.state_dict().items()))
             if torch.is_tensor(p) and p.is_floating_point() and i % 37 == 0)
    LOG.info("weights loaded (%d buffers not in the file), fingerprint=%.6e, training-mode modules: %d, model class %s",
             len(missing), fp, sum(1 for m in lm.modules() if m.training), type(lm.model.model).__name__)
    emit_lead = bool(cfg.dataloader.get("emit_lead_hours", True))
    ds_cfg = OmegaConf.to_container(cfg.dataloader.test.datasets, resolve=True)

    def raw_ds(name, drop_none=False):
        g = {k: x for k, x in ds_cfg[name].items() if not (k == "reorder" and x is None)}
        if drop_none:
            g.pop("drop", None)
        return open_dataset(g)

    out_raw = raw_ds("out_hres")
    lat_all = np.asarray(out_raw.latitudes, dtype=np.float64)
    lon_all = wrap180(np.asarray(out_raw.longitudes, dtype=np.float64))
    n_grid = lat_all.size
    in_full = raw_ds("in_lres", drop_none=True)        # nothing dropped: the 70 variables
    in_idx = in_full.name_to_index
    full_vars = [v for v, _ in sorted(in_idx.items(), key=lambda kv: kv[1])]
    hres_raw = raw_ds("in_hres")
    h_idx = hres_raw.name_to_index
    h_vars = [v for v, _ in sorted(h_idx.items(), key=lambda kv: kv[1])]
    h_lat = np.asarray(hres_raw.latitudes, np.float64)
    h_lon = np.asarray(hres_raw.longitudes, np.float64)
    assert h_lat.size == n_grid and all(v in h_idx for v in TIME_VARS), (h_lat.size, n_grid, h_vars)
    LOG.info("grids: out_hres %d points, in_lres %d points x %d variables, in_hres variables %s", n_grid, in_full.shape[-1],
             len(full_vars), h_vars)

    # ---- anchor: the dataset proves the two input paths once
    ds = dm.ds_test
    shard_sizes = {n: [int(s.data.shape[-1])] for n, s in ds.datasets.items()}
    ds.set_comm_group_info(0, 0, 0, 1, 0, 1, shard_sizes)
    ds.per_worker_init(1, 0)
    n2i_out_model = dm.data_indices["out_hres"].model.output.name_to_index
    states = [v for v in SAVE_VARS if v in n2i_out_model]
    if states != list(SAVE_VARS):
        raise SystemExit(f"FATAL: the model lacks outputs {sorted(set(SAVE_VARS) - set(states))}; it has {sorted(n2i_out_model)}")
    out_cols = [n2i_out_model[v] for v in states]
    AG_ATTR = "off"
    if ag is not None:
        unknown = sorted(set(ag["map"]) - set(n2i_out_model))
        if unknown:
            raise SystemExit(f"FATAL: autoguidance weight map names {unknown} are not outputs {sorted(n2i_out_model)}")
        gvec = torch.full((max(n2i_out_model.values()) + 1,), ag["w"] - 1.0, dtype=torch.float32, device=device)
        for name, wv in ag["map"].items():
            gvec[n2i_out_model[name]] = float(wv) - 1.0
        if float(gvec.abs().max()) == 0.0:
            raise SystemExit("FATAL: autoguidance requested with every weight equal to 1 (no effect)")
        if abs(ag["fingerprint"] - fp) < 1e-9 * max(1.0, abs(fp)):
            raise SystemExit("FATAL: the autoguidance weak weights equal the main weights (fingerprint)")
        strong_fn = lm.model.model.fwd_with_preconditioning
        weak_fn = ag["weak"].model.fwd_with_preconditioning
        ag_calls = {"n": 0, "rms": 0.0}

        def _autoguided(*a, **kw):   # no fallback: any failure stops the job (a silent unguided row would be a wrong row)
            D = strong_fn(*a, **kw)
            Dw = weak_fn(*a, **kw)
            out = {}
            for k in D:
                if D[k].shape[-1] != gvec.numel() or Dw[k].shape != D[k].shape:
                    raise RuntimeError(f"autoguidance: output {k} {tuple(D[k].shape)} weak {tuple(Dw[k].shape)} weights {gvec.numel()}")
                diff = D[k] - Dw[k].to(D[k].dtype)
                ag_calls["rms"] += float(diff.float().pow(2).mean().sqrt())
                out[k] = D[k] + gvec.to(D[k].dtype) * diff
            ag_calls["n"] += 1
            return out

        lm.model.model.fwd_with_preconditioning = _autoguided
        wnames = {v: round(float(gvec[i]) + 1.0, 4) for v, i in sorted(n2i_out_model.items(), key=lambda kv: kv[1])}
        AG_ATTR = json.dumps(dict(weak=ag["file"], weak_fingerprint=ag["fingerprint"], weights=wnames,
                                  formula="D + (w - 1) (D - D_weak), every sampler call, all sigma"))
        LOG.info("AUTOGUIDANCE ACTIVE %s", AG_ATTR)
    if is_main:
        LOG.info("OUTPUTS model has %d (%s); written by name: %s at columns %s", len(n2i_out_model),
                 " ".join(v for v, _ in sorted(n2i_out_model.items(), key=lambda kv: kv[1])), list(states), out_cols)
    hits = [r for r in resolve_rows(ds.datasets["out_hres"], anchor_lead) if r[1] == anchor_date]
    if len(hits) != 1:
        raise SystemExit(f"FATAL: {len(hits)} rows for the anchor {anchor_date} +{anchor_lead} h in the test split")
    a_idx = hits[0][0]
    sample = ds.get_sample(a_idx)
    rd_in, rd_h = ds.datasets["in_lres"], ds.datasets["in_hres"]
    sel_i = [in_idx[v] for v, _ in sorted(rd_in.name_to_index.items(), key=lambda kv: kv[1])]
    sel_h = [h_idx[v] for v, _ in sorted(rd_h.name_to_index.items(), key=lambda kv: kv[1])]

    def member_in(a70):   # raw (70 vars, points) -> the dataset's sample layout (dates, ensemble, points, selected vars)
        return torch.from_numpy(np.ascontiguousarray(a70[sel_i].T[None, None]))

    def hres_in(a11):     # raw (in_hres vars, points) -> the dataset's sample layout
        return torch.from_numpy(np.ascontiguousarray(a11[sel_h].T[None, None]))

    def hres_row(valid):  # the anchor's constants + the time forcings of this valid time, raw layout
        x = h_anchor.copy()
        f = time_forcings(valid, h_lat, h_lon)
        for v in TIME_VARS:
            x[h_idx[v]] = f[v].astype(np.float32)
        return x

    ctl70 = np.asarray(in_full[a_idx][:, 0, :])
    chk = member_in(ctl70)
    if not (chk.shape == sample["in_lres"].shape and chk.dtype == sample["in_lres"].dtype and torch.equal(chk, sample["in_lres"])):
        raise SystemExit("FATAL: member_in differs from the dataset's in_lres sample on the anchor row")
    h_anchor = np.asarray(hres_raw[a_idx][:, 0, :]).astype(np.float32)
    chk = hres_in(h_anchor)
    if not (chk.shape == sample["in_hres"].shape and chk.dtype == sample["in_hres"].dtype and torch.equal(chk, sample["in_hres"])):
        raise SystemExit("FATAL: hres_in differs from the dataset's in_hres sample on the anchor row")
    a_valid = dt.datetime.strptime(anchor_date, "%Y%m%d") + dt.timedelta(hours=anchor_lead)
    h_calc = hres_row(a_valid)
    dmax = {v: float(np.abs(h_calc[h_idx[v]].astype(np.float64) - h_anchor[h_idx[v]].astype(np.float64)).max()) for v in TIME_VARS}
    if is_main:
        LOG.info("ANCHOR %s +%d h row %d: member_in and hres_in equal the dataset sample; computed forcings max |diff| %s",
                 anchor_date, anchor_lead, a_idx, dmax)
    if not torch.equal(hres_in(h_calc), sample["in_hres"]):
        raise SystemExit(f"FATAL: computed forcings differ from the dataset's in_hres sample on the anchor row: {dmax}")
    del sample

    # ---- per-case inputs
    old_store, old_rows = None, {}
    if mode == "test":
        old_store = zarr.open_group(os.environ["MEMBER_IN_STORE"], mode="r")
        assert list(old_store.attrs["variables"]) == full_vars
        old_rows = {(r["hdate"], int(r["lead"])): i for i, r in enumerate(old_store.attrs["row_map"])}
        box = (lat_all >= BOX[0]) & (lat_all <= BOX[1]) & (lon_all >= BOX[2]) & (lon_all <= BOX[3])

    def members_of(date, lead):
        if mode == "test":
            return np.asarray(old_store["data"][old_rows[(date, lead)]])            # (70, members, points)
        g = zarr.open_group(str(Path(os.environ["XSET_IN"]) / f"{date}.zarr"), mode="r")
        assert list(g.attrs["variables"]) == full_vars, "input store variables differ from the global in_lres store"
        assert np.array_equal(np.asarray(g["latitudes"][:]), np.asarray(in_full.latitudes))
        assert np.array_equal(np.asarray(g["longitudes"][:]), np.asarray(in_full.longitudes))
        return np.asarray(g["data"][list(g.attrs["leads"]).index(lead)])

    import netCDF4
    part = os.environ.get("PART", "x")
    records = []
    n_draws = n_finite = n_skip = 0
    for date, lead in cases:
        name = f"predictions_{date}_step{lead:03d}.nc"
        if mode == "predict" and (outdir / name).exists():
            n_skip += 1
            LOG.info("SKIP %s exists", outdir / name)
            continue
        valid = dt.datetime.strptime(date, "%Y%m%d") + dt.timedelta(hours=lead)
        mem70 = members_of(date, lead)
        assert mem70.shape == (len(full_vars), mem70.shape[1], in_full.shape[-1]) and mem70.shape[1] >= n_mem, mem70.shape
        assert np.isfinite(mem70[:, :n_mem]).all(), f"non-finite member input {date} +{lead}"
        in_hres = hres_in(hres_row(valid)).unsqueeze(0).to(device)
        tmpl = {}
        if mode == "predict":
            with netCDF4.Dataset(str(Path(os.environ["XSET_TEMPLATE"]) / name)) as d:
                d.set_auto_mask(False)
                for k in ("lat_hres", "lon_hres", "point_index", "y", "x", "lat_lres", "lon_lres", "lres_index", "why", "imerg_tp12"):
                    tmpl[k] = np.asarray(d[k][:])
                assert [str(s) for s in d["weather_state"][:]] == states, "template variables differ"
            pidx = tmpl["point_index"].astype(np.int64)
            dll = max(float(np.abs(lat_all[pidx] - tmpl["lat_hres"]).max()), float(np.abs(lon_all[pidx] - tmpl["lon_hres"]).max()))
            if dll > 1e-9:
                raise SystemExit(f"FATAL: template points of {name} are not this model's grid points (max diff {dll:.3g} deg)")
        else:
            pidx = np.flatnonzero(box)
        cseeds = case_seeds(date, lead, n_mem)
        if is_main:
            LOG.info("CASE %s +%d h valid %s: %d points written, seeds %s", date, lead, valid, pidx.size, cseeds)
        preds, glob_tp, glob_u, glob_v = [], [], [], []
        for km, seed in enumerate(cseeds):
            batch = {"in_lres": member_in(mem70[:, km, :]).unsqueeze(0).to(device), "in_hres": in_hres}
            s = seed   # the same seed on every rank (one global noise field, see GlobalNoise)
            torch.manual_seed(s); np.random.seed(s % (2**32)); random.seed(s)
            torch.cuda.manual_seed_all(s)
            t1 = time.time()
            gn = GlobalNoise(n_grid, world, rank)
            with torch.inference_mode(), gn:
                pred = lm.model.predict_step(batch, model_comm_group=mcg, gather_out=True,
                                             **({"lead_hours": torch.tensor([float(lead)], device=device)} if emit_lead else {}),
                                             noise_scheduler_params=PW_SCHED, sampler_params=PW_SAMPLER)
            pt = pred["out_hres"] if isinstance(pred, dict) else pred
            if world > 1:
                import torch.distributed as dist
                if len(gn.full) != 1:
                    raise SystemExit(f"FATAL: rank {rank}: {len(gn.full)} full-field noise draws in one member (want 1), "
                                     f"{gn.other} other randn calls")
                pd_ = pt[0, 0, 0].double()
                mine = torch.tensor([gn.full[0][0], gn.full[0][1], float(pd_.sum().item()), float((pd_ * pd_).sum().item()),
                                     float(gn.other)], dtype=torch.float64, device=device)
                allr = [torch.zeros_like(mine) for _ in range(world)]
                dist.all_gather(allr, mine, group=mcg)
                allr = torch.stack(allr).cpu().numpy()
                same = bool((allr == allr[0]).all())
                if is_main:
                    LOG.info("RANKCHECK case=%s seed=%d noise sum/sumsq %s output sum/sumsq %s identical on %d ranks: %s",
                             date, seed, allr[0, :2].tolist(), allr[0, 2:4].tolist(), world, same)
                if not same:
                    raise SystemExit(f"FATAL: noise or gathered output differ across ranks for {date} seed {seed}")
            p = pt[0, 0, 0].float().cpu().numpy()
            if p.shape[0] != n_grid:
                raise SystemExit(f"FATAL: gathered output grid {p.shape} vs {n_grid}")
            n_draws += 1; n_finite += int(bool(np.isfinite(p).all()))
            if is_main:
                preds.append(p[pidx][:, out_cols].astype(np.float32))
                glob_tp.append(p[:, n2i_out_model["tp"]].copy()); glob_u.append(p[:, n2i_out_model["10u"]].copy())
                glob_v.append(p[:, n2i_out_model["10v"]].copy())
                LOG.info("DRAW case=%s lead=%d seed=%d %.0fs finite=%s peak_alloc_GiB=%.2f", date, lead, seed, time.time() - t1,
                         bool(np.isfinite(p).all()), torch.cuda.max_memory_allocated(device) / 2**30)
                if ag is not None:
                    if ag_calls["n"] == 0:
                        raise SystemExit("FATAL: autoguidance is on but the sampler never called the guided denoiser")
                    LOG.info("AUTOGUIDANCE draw: %d guided calls, mean rms(D - D_weak) %.4e (normalised units)", ag_calls["n"],
                             ag_calls["rms"] / ag_calls["n"])
                    ag_calls["n"] = 0; ag_calls["rms"] = 0.0
            del pred, pt, p
        if not is_main:
            continue
        yp = np.stack(preds)
        attrs = dict(model=MODEL_LABEL, row=row_label, ckpt_step=step, weights=ema, fingerprint=fp, date=date, lead=lead,
                     sampler=json.dumps({**PW_SCHED, **PW_SAMPLER}), autoguidance=AG_ATTR, seeds=json.dumps(cseeds), seed_base=SEED_BASE,
                     seed_formula=SEED_FORMULA, matmul=torch.get_float32_matmul_precision(), xset="XSET-1",
                     member_mode="pf", member_store=os.environ.get("XSET_IN", os.environ.get("MEMBER_IN_STORE", "")),
                     member_rule="draw k conditioned on input member eefo pf k+1 (k 0-based), seed derive_draw_seed(1234, date, lead, k)",
                     in_hres="6 constants of the dataset anchor row + 5 time forcings computed at date + lead (anchor-checked)",
                     anchor=f"{anchor_date}:{anchor_lead}", tp_units="m per 12 h")
        if mode == "test":
            with netCDF4.Dataset(os.environ["TEST_REF"]) as d:
                d.set_auto_mask(False)
                rst = [str(s) for s in d["weather_state"][:]]
                ref = np.asarray(d["y_pred"][0, :n_mem])
                rlat = np.asarray(d["lat_hres"][:])
            assert rlat.size == pidx.size and float(np.abs(rlat - lat_all[pidx]).max()) == 0.0, "reference points differ"
            diff = {v: float(np.abs(yp[:, :, j] - ref[:, :, rst.index(v)]).max()) for j, v in enumerate(states)}
            ok = max(diff.values()) == 0.0
            LOG.info("XSET_TEST %s +%d h, %d members, %d points: max |y_pred - reference| %s -> %s", date, lead, n_mem,
                     pidx.size, diff, "XSET_TEST_PASS" if ok else "XSET_TEST_FAIL")
            if ok:
                (outdir / "XSET_TEST_PASS").write_text(json.dumps(dict(case=f"{date}:{lead}", members=n_mem, ref=os.environ["TEST_REF"],
                                                                      step=step, ema=ema, utc=time.strftime("%FT%TZ", time.gmtime()))))
            else:
                raise SystemExit("FATAL: the out-of-store path does not reproduce the reference file")
            continue
        san, bad = sanity(yp, tmpl["y"][0], states)
        LOG.info("SANITY %s +%d h against the 9 km control at %d points: %s%s", date, lead, pidx.size, json.dumps(san),
                 f" VIOLATED {bad}" if bad else "")
        if bad and os.environ.get("XSET_SANITY") == "strict":
            raise SystemExit(f"FATAL: sanity bounds violated for {date} +{lead} h: {bad}")
        hist = tail_histograms(lat_all, np.stack(glob_tp), np.stack(glob_u), np.stack(glob_v))
        hdir = Path(os.environ["XSET_HIST"]); hdir.mkdir(parents=True, exist_ok=True)
        np.savez(hdir / f"{row_label}_{date}_step{lead:03d}.npz", **hist)
        tmp = outdir / (name + ".part")
        write_row_file(tmp, lat=tmpl["lat_hres"], lon=tmpl["lon_hres"], point_index=pidx, states=states, y=tmpl["y"][0],
                       y_pred=yp, x=tmpl["x"][0][:yp.shape[0]], lat_lres=tmpl["lat_lres"], lon_lres=tmpl["lon_lres"],
                       lres_index=tmpl["lres_index"], extra={"why": tmpl["why"], "imerg_tp12": tmpl["imerg_tp12"]}, attrs=attrs)
        os.replace(tmp, outdir / name)
        records.append(dict(date=date, lead=lead, file=name))
        (outdir / f"records_{part}.json").write_text(json.dumps(records, indent=1))
        LOG.info("WROTE %s", outdir / name)
    if mcg is not None:
        import torch.distributed as dist
        dist.barrier(); dist.destroy_process_group()
    if is_main:
        LOG.info("FINITE_DRAWS %d of %d", n_finite, n_draws)
        LOG.info("XSET_ALL_DONE mode=%s %d files written, %d skipped", mode, len(records), n_skip)
    if n_finite != n_draws:
        raise SystemExit(f"FATAL: {n_draws - n_finite} of {n_draws} draws are not finite")


if __name__ == "__main__":
    main()
