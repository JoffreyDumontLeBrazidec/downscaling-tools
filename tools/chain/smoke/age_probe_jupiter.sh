#!/bin/bash
# Can a pending job KEEP its queue age while it is made unable to start? (review of thread I, 30 Nov 2026)
# Five 1-node booster sleep jobs (20 min limit), measured with squeue/scontrol/sprio every 120 s for ~50 min:
#   a plain                         (reference: age from submit)
#   b --begin=now+20min             (begin delay: expected no age until eligible)
#   c plain; at t=10 min `scontrol update StartTime=now+15min`  (does age survive a begin set later?)
#   d plain; at t=10 min `scontrol update Dependency=afterany:<e>`; e cancelled at t=25 min (age after a hold?)
#   e plain helper, cancelled at t=25 min
# Best run while the booster is drained (nothing starts, pure queue measurement). At the end every job of the
# probe still pending or running is cancelled (owner word "go jupiter overlap proof" + reviewer addition).
# Usage on a Jupiter login node: nohup bash age_probe_jupiter.sh <dir> > <dir>/age_probe.out 2>&1 &
set -u
DIR=${1:?dir}; mkdir -p "$DIR"; cd "$DIR"
S=(sbatch --parsable --account=e-sta-destine --partition=booster --nodes=1 --gpus-per-node=4 --time=00:20:00 -o "$DIR/%x_%j.out" --wrap="sleep 900")
a=$("${S[@]}" -J agep_a); b=$("${S[@]}" -J agep_b --begin=now+20minutes); c=$("${S[@]}" -J agep_c)
d=$("${S[@]}" -J agep_d); e=$("${S[@]}" -J agep_e)
echo "jobs a=$a b=$b c=$c d=$d e=$e at $(date -u +%FT%TZ)"
snap() {
  for j in $a $b $c $d $e; do
    echo "$(date -u +%FT%TZ) $j $(scontrol show job $j 2>/dev/null | grep -oE '(JobName|JobState|Reason|SubmitTime|EligibleTime|AccrueTime|StartTime|Dependency)=[^ ]*' | tr '\n' ' ') SPRIO: $(sprio -h -j $j -o '%Y %A' 2>/dev/null)"
  done
}
for k in $(seq 0 25); do
  t=$((k * 120))
  if [[ $t -eq 600 ]]; then
    echo "$(date -u +%FT%TZ) UPDATE c StartTime=now+15min: $(scontrol update JobId=$c StartTime=now+15minutes 2>&1; echo rc=$?)"
    echo "$(date -u +%FT%TZ) UPDATE d Dependency=afterany:$e: $(scontrol update JobId=$d Dependency=afterany:$e 2>&1; echo rc=$?)"
  fi
  if [[ $t -eq 1500 ]]; then echo "$(date -u +%FT%TZ) CANCEL helper e: $(scancel $e 2>&1; echo rc=$?)"; fi
  snap
  sleep 120
done
echo "$(date -u +%FT%TZ) END: cancelling the probe jobs: $(scancel $a $b $c $d $e 2>&1; echo rc=$?)"
