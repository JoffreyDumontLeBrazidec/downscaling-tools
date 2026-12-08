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

## N23 = November 2023 (8 Dec 2026, thread "Judge when the nudged fine-tune has converged")
Test month of the nudged fine-tunes (FN FS-282 vs F0 FS-277, parent FS242C_600k): operational 48r1, before the nudged 2024 set,
outside lane training / selection / XSET-1. Docs: `fine-scale-o320-o1280/in-progress/support/20261208_nudged_convergence/`.
Own Atos root R23=/ec/res4/scratch/ecm5702/agent-work/20261208-mi-n23 (`m24_env.sh n23`), because the 20261207 root's dt_branch
has no n23 and the XSET-1 list inputs start too late (IBTrACS extract 2023-12-20, scan 2024-01-01).
Root layout (once): `$R23/dt` = this branch; `ln -s dt $R23/dt_branch`; `ln -s <20261207 root>/dt_main $R23/dt_main` (read-only use);
`ln -s dt_branch/kits/20261207-mi24-score $R23/kit`; `mkdir -p $R23/lists_in $R23/scan $R23/logs $R23/tmp`.
Before step 1 of "Steps per set":
a. IBTrACS extract: `python3 $R23/dt/kits/20261116-extremes-set/ibtracs_extract.py /home/ecm5702/perm/obs/ibtracs/20261116/ibtracs.last3years.list.v04r01.csv $R23/lists_in/ibtracs_n23_extract.csv.gz --start 2023-10-25 --end 2023-12-15` (check the script's date format first).
b. Station tp scan: `sbatch -o $R23/logs/%x-%j.out $R23/kit/m24_scan.sbatch n23 20231101 20231210` -> `$R23/scan/exceed_2023*.csv`
   (m24_setup.sh passes `--scan-glob exceed_2023*.csv*` to make_s24_lists.py; default stays exceed_2024*).
Then steps 1-2 with set n23 (`bash $R23/kit/m24_setup.sh n23`, read the diff and the list counts: an EMPTY rain list means the
scan was not read). Draws on Jupiter need a kit checkout whose mi_set.sh knows 202311 (this branch; never switch the live one).
Not verified on 8 Dec: station observations 4 Nov..10 Dec 2023 in STVL for the global box (1-3 Nov Europe verified).
