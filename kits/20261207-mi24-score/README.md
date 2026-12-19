# Score the 2024 paper months J24 (Jan 2024) and JUL24 (Jul 2024) like S24 (7 Dec 2026)

Thread "Score the 2024 paper months". Docs record: `epics/paper-o320-o1280/in-progress/20261117_month_inference_set_s25.md`
(STATE + section "2024 months scoring"), ledger rows 175 and 198. S24 precedent (same steps, Sep 2024): docs
`paper-o320-o1280/support/20261130_paper_figs_s24/` (README + atos_jobs/) and `support/20261126_s24_station_controls/`.

Model row = GL512_450k (GL512 450k EMA-2000, seed base 1234), MI month draws: 10 members = one draw per eefo input member,
20 leads +12..+240 h. Controls inside every row file: input ENS (eefo pf 1-10, O320); separate row ENS9 (enfo pf 1-10, O1280).
Scores = eval.cli obs_points at main 51bf4c0 (PR 65, quaver way), fair CRPS / spread / ensemble-mean RMSE against SYNOP stations.
Cards = HAND-MADE quaver render of those scores (not official: no prepml).

## Layout
Atos root R=/ec/res4/scratch/ecm5702/agent-work/20261207-mi24-score: `dt_branch` (worktree of this branch), `dt_main` (worktree
at 51bf4c0), `kit` -> `dt_branch/kits/20261207-mi24-score` (sbatch copies the script to the spool, so the jobs find the kit
through this link), `<set>/` = XSET_WORK of the month (`xset_set.env`, lists, grib, stores -> MI stores, cache, rows, scores_q,
cards_q, logs, state). Jupiter: `outputs/<set>_20261207/rows/{ENS9,GL512_450k}`.

## Steps per set (j24, jul24)
1. Atos login: `bash $R/kit/m24_setup.sh <set>` (env, store links, lists via make_s24_lists.py --month). Read its diff vs S24.
2. Atos login: `cd $R/<set> && SBATCH_ACCOUNT=ecaifs DRY=1 bash $R/kit/m24_submit_controls.sh <set>`, then without DRY:
   cache v1 + v2q, 9 km ENS GRIB (11 jobs, pl not needed, sfc partly on tape), ENS9 rows (16 jobs afterok).
   Done: `ls $R/<set>/rows/ENS9/predictions_*.nc | wc -l` = 620; `grep CACHE_V2Q_DONE $R/<set>/logs/m24_cache_v2q-*.out`.
3. JUL24 only: GL512_450k draws on Jupiter (11 jobs `mi_predict.sbatch GL512_450k <3 dates>`, as J24 R6, ~244 GH200-h).
4. ac6-101 nohup: `bash $R/kit/m24_ens9_to_jupiter.sh <set>` (~105 GB) -> LISTS_EQUAL + ENS9_COPY_DONE.
5. Jupiter login: `bash <copy of m24_jup_rows.sh> <set>` after the draws are complete (31 dates x 20 npz) -> ROWS_DONE n=620.
6. ac6-101 nohup: `bash $R/kit/m24_rows_from_jupiter.sh <set>` -> LISTS_EQUAL + ROWS_BACK_DONE n=620.
7. Atos: `sbatch -o $R/<set>/logs/%x-%j.out $R/kit/m24_score_q.sbatch <set>` -> M24_Q_DONE, CARDS_DONE;
   scores `$R/<set>/scores_q/{GL512_450k,ENS9}/` (scores_per_date.csv, summary.csv, paired.csv), cards `$R/<set>/cards_q/`.
Traps: verify copies by sorted name+size lists, never du; Atos drops the caller's env (xset_set.env in the submit dir);
SBATCH_ACCOUNT=ecaifs (nf 100-job limit); quaver 3.8.1 (3.8.2 owner-only); scratch purge 30 days after last access.

## Any model row (19 Dec 2026, ledger 198/205: FS242C_600k = the paper model)
`m24_chain_row.sh <set> <ROW>` runs steps 4-7 unattended ON ac6-101 (`nohup ... > $R/<set>/logs/chain_<ROW>.log 2>&1 &`):
gate on 620 MI npz, ENS9 -> Jupiter unless lists already equal, `m24_jup_rows.sh <set> <ROW>` over ssh, rows back, then
`m24_score_row.sbatch <set> <ROW>` (scores ROW, and ENS9 if not yet scored) -> `m24_cards_row.sh` (ROW vs input, vs ENS9,
vs GL512_450k when scored). Ends CHAIN_SUBMITTED ... job=<id>; the job ends M24_ROW_Q_DONE.
