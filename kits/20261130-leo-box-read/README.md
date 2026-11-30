# Leonardo 1-GPU E2 box read (30 Nov 2026)

One E2 Europe box read (o320 -> o1280, 36 -> 9 km) as a Slurm array of 1-GPU jobs on Leonardo:
one task = one of the 30 seed-locked 2023 dates, 10 members, leads +12..+72 h; then one scoring job
(afterany) running `eval.cli evaluate --lane o320_o1280_e2_tp --host leonardo_box --only precip_read,box_spectra,obs_points`.
Record: docs `epics/misc/20261130_decision_rate.md` s17 (plan R3).

Deployed copy (source of truth for the live jobs): `L=/leonardo_work/DestE_340_26/users/jdumontl/sandbox/20261130-box-read-1gpu`
(`$L/kit/`, `$L/submit_box_read.sh`, `$L/HANDOFF.md`). Files here are the same scripts, kept in the repository.

Submit: `$L/submit_box_read.sh <base ckpt> <run_label> [array --time]` (needs `inference-ema2000-<name>` beside the base ckpt).

Measured (smoke 65606643, boost_qos_dbg, 30 Nov): 1 A100 64 GB, max_allocated 31.3 GB, model load ~3.5 min,
79 s per draw (one member, one lead; EDM Karras 30 steps, 59 NFE). A task (60 draws) ~85 min.

Limits:
- Predict reads the checkpoint's zarr test split: all members draw from ONE input row. obs_points fair CRPS
  and spread are single-input diagnostics (`ensemble_score_valid = false`), never ensemble scores. Member
  reads need the eefh pf member stores (Atos `/ec/res4/scratch/ecm5702/20261104-ens-member-box/stores{,_leads}/`).
- env.sh and the host profile carry the training tree of the checkpoint (anemoi-core 907e36c1): change both for another checkpoint.
- No number from this route has been compared with a reference read on Jupiter/AG yet.
