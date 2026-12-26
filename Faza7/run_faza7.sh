#!/usr/bin/env bash
# Phase 7. Usage: bash Faza7/run_faza7.sh control|audit|A2-control|repro|videos|A6|A6-final|report|all
# Finished parts are skipped (their result files exist), so the script can be restarted.
set -euo pipefail
cd "$(dirname "$0")/code"
PY="${PY:-../../Faza5/.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SHARED=../../Faza5/models/stage3_shared.zip
A2_TOTAL=1900   # A2 control: all control steps per placement attempt (1600 policy + 293 scripted on dev, rounded up)

word() {  # word <result dir> <args...>
  local out="../results/$1"; shift
  if [ -f "$out/summary.json" ]; then echo "skip $out"; return; fi
  echo "$(date +%H:%M) $out"
  "$PY" -m stage2_letters.word_manager "$@" --out "$out" > /dev/null
}

control() {  # Phase 7 code = Phase 6 code on the Phase 6 dev set (compare with Faza6/results/control/stage2)
  word audit/control/stage2 --scenes 150 --seed 1102000
}

audit() {
  "$PY" -m faza7.audit > /dev/null
  echo "audit -> results/audit"
}

A2_control() {  # Stage 3, straight path vs 12 cm, 4 repairs; limit chosen on the dev set (seed 1102000)
  for seg in 0 0.12; do
    word "audit/A2_control/dev_phase6_protocol/segment$seg" --scenes 150 --seed 1102000 --repair 4 \
      --segment-length $seg --attempt-budget 1600 --shared $SHARED
  done
  for seg in 0.12 0; do
    word "audit/A2_control/final/stage3_segment$seg" --scenes 500 --seed 1202000 --repair 4 \
      --segment-length $seg --attempt-total $A2_TOTAL --shared $SHARED
  done
  "$PY" -m faza7.a2_control
}

repro() {  # final configuration re-run on the first 50 final scenes, compared with the stored Phase 6 records
  word audit/repro/stage2_first50 --scenes 50 --seed 1202000
  word audit/repro/stage3_first50 --scenes 50 --seed 1202000 --shared $SHARED
  "$PY" -m faza7.repro
}

videos() {  # one successful and one failed scene of the final configuration (Stage 2, A1-4, final scenes)
  mkdir -p ../plots/videos
  local ok=../plots/videos/success_stage2_A1-4_scene0.gif bad=../plots/videos/failure_stage2_A1-4_scene4.gif
  [ -f $ok ] || "$PY" -m faza7.replay --index 0 --title "Stage 2, A1-4, final scenes" --gif $ok
  [ -f $bad ] || "$PY" -m faza7.replay --index 4 --title "Stage 2, A1-4, final scenes" --gif $bad
}

A6() {  # 2 arms x 3 seeds, two runs at a time (12 environments each)
  "$PY" -m faza7.a6_tasks > /dev/null
  mkdir -p ../runs/A6
  for seed in 0 10000 20000; do for arm in scratch transfer; do echo "$arm $seed"; done; done | \
    xargs -P 2 -L 1 bash -c '
      run=../runs/A6/$0/seed$1
      if grep -q total_interactions "$run/config.json" 2>/dev/null; then echo "skip $run"; exit 0; fi
      echo "$(date +%H:%M) start A6-$0 seed $1"
      '"$PY"' -m faza7.train_a6 --arm $0 --seed $1 > ../runs/A6/$0_seed$1.log 2>&1
      echo "$(date +%H:%M) done A6-$0 seed $1"'
}

A6_final() {  # once, after all six runs: last checkpoints on the 300 final tasks
  "$PY" -m faza7.a6_final
  "$PY" -m faza7.a6_report
}

report() {
  "$PY" -m faza7.audit > /dev/null
  "$PY" -m faza7.a2_control
  "$PY" -m faza7.stage_compare > /dev/null
  "$PY" -m faza7.a6_report > /dev/null || true
  "$PY" -m faza7.final_tables
  "$PY" -m faza7.diagrams
}

case "${1:-all}" in
  control) control ;;
  audit) audit ;;
  A2-control) A2_control ;;
  repro) repro ;;
  videos) videos ;;
  A6) A6 ;;
  A6-final) A6_final ;;
  report) report ;;
  all) control; audit; A2_control; repro; videos || echo "videos failed"; A6; A6_final; report; date > ../runs/ALL_DONE ;;
  *) echo "unknown: $1"; exit 1 ;;
esac
