# Sourced by every m24 script (7 Dec 2026, thread "Score the 2024 paper months"). Usage: source m24_env.sh <set: j24|jul24|s24>
# Set = an IFS-48r1 month of the month-inference kit (mi_set.sh). Everything goes under one Atos scratch root.
M24_SET=${1:?set j24|jul24}
case $M24_SET in j24) M24_MONTH=202401 ;; jul24) M24_MONTH=202407 ;; s24) M24_MONTH=202409 ;; n23) M24_MONTH=202311 ;; *) echo "FATAL set $M24_SET" >&2; return 2 ;; esac
M24_ROOT=/ec/res4/scratch/ecm5702/agent-work/20261207-mi24-score
M24_X1=/ec/res4/scratch/ecm5702/agent-work/20261116-extremes-set   # XSET-1 folder: IBTrACS extract + station tp scan of 2024-2025
M24_IBTRACS=$M24_X1/ibtracs_2024_2025_extract.csv.gz; M24_SCAN=$M24_X1/scan_gz
# N23 (Nov 2023, 8 Dec 2026) has its own root (the 20261207 root's dt_branch has no n23) and its own list inputs (the XSET-1 ones start 2023-12-20 / 2024-01-01).
# Root layout as the 20261207 one: dt_branch (this kit's commit), dt_main (main 51bf4c0, a link to the 20261207 dt_main is fine), kit -> dt_branch/kits/20261207-mi24-score.
if [[ $M24_SET == n23 ]]; then M24_ROOT=/ec/res4/scratch/ecm5702/agent-work/20261208-mi-n23; M24_IBTRACS=$M24_ROOT/lists_in/ibtracs_n23_extract.csv.gz; M24_SCAN=$M24_ROOT/scan; fi
M24_N=$M24_ROOT/$M24_SET                       # XSET_WORK of the set (xset_set.env, grib/, stores/, rows/, scores_q/, cards_q/)
M24_DT=$M24_ROOT/dt_main                       # downscaling-tools main at 51bf4c0 (PR 65, quaver-way obs_points) = S24 rescore code
M24_MI=/ec/res4/scratch/ecm5702/agent-work/20261117-month-inference   # MI input stores stores/in/<d>.zarr, stores/check/in_<d>.done
M24_S24N=/ec/res4/scratch/ecm5702/agent-work/20261125-s24-set         # S24 set: xset_set.env model, orography GRIB, station scan
M24_W=/ec/res4/scratch/ecm5702/agent-work/20261130-s24-ag30           # card converter csv_to_scorecard_cache_v3.py, read_cache.py
M24_PY=/usr/local/apps/python3/3.13.16-01/bin/python3
M24_J=/e/data1/jureap-data/ecmwf/users/jdumont
M24_JOUT=$M24_J/outputs/${M24_SET}_20261207    # Jupiter: rows/ENS9 templates in, rows/GL512_450k out (mi_to_rows)
M24_JMI=$M24_J/outputs/month_inference_$M24_SET/rows   # Jupiter MI npz rows (<ROW>/<date>/pred_<date>_step<LLL>.npz)
M24_DATES=$(n=$(date -u -d "${M24_MONTH}01 +1 month -1 day" +%d); for i in $(seq -w 1 $n); do echo -n "$M24_MONTH$i "; done)
M24_DATES=${M24_DATES% }
M24_NDATES=$(echo $M24_DATES | wc -w)
M24_LEADS=12,24,36,48,60,72,84,96,108,120,132,144,156,168,180,192,204,216,228,240
