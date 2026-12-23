#!/usr/bin/env bash
# Three GRPO settings x two seeds, each: train -> dev eval -> regression eval -> summary.
#
#   kl0        SFT v2 start, 150 steps, curriculum, KL off
#   kl001      same, default KL (0.01)                      <- the reference arm
#   emptygold  same as kl001, plus zero-result training questions
#
# Usage (from anywhere):
#   bash scripts/run_seed_sweep.sh                       # all 6 runs, one after another
#   SEEDS="1" CONFIGS="kl0 kl001" bash scripts/run_seed_sweep.sh
#   SMOKE=1 bash scripts/run_seed_sweep.sh               # quick test of the whole pipeline
#
# Safe to stop and rerun: a finished stage leaves a marker in logs/sweep/ and is skipped;
# an interrupted stage starts again from its beginning. To redo a stage, delete its marker.
# If a stage fails, the rest of that run is skipped and the sweep continues with the next.
#
# Seeds go round-robin (every setting gets seed 1, then seed 2, ...), so stopping early
# still leaves complete, comparable sets.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

SEEDS=${SEEDS:-"1 2"}
CONFIGS=${CONFIGS:-"kl0 kl001 emptygold"}
SMOKE=${SMOKE:-0}
PY=.venv/bin/python
LOGS=logs/sweep
STEPS=150; PREFIX=grpo_; EVAL_EXTRA=(); REG_EXTRA=()
if [ "$SMOKE" = 1 ]; then
  STEPS=1; PREFIX=smoke_; EVAL_EXTRA=(--limit 16); REG_EXTRA=(--tasks mmlu)
fi

declare -A FLAGS=(
  [kl0]="--beta 0"
  [kl001]="--beta 0.01"
  [emptygold]="--beta 0.01 --keep-empty-gold"
)
for c in $CONFIGS; do
  [ -n "${FLAGS[$c]:-}" ] || { echo "unknown config '$c' (known: ${!FLAGS[*]})"; exit 2; }
done

mkdir -p "$LOGS"
exec 9>"$LOGS/.lock"
flock -n 9 || { echo "another sweep is already running"; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "$used" -gt 2000 ]; then
  echo "GPU already has ${used} MiB in use; wait for that job to finish first."; exit 1
fi
trap 'echo "interrupted"; exit 130' INT TERM

# stage RUN NAME CMD... : run once, log to logs/sweep/RUN.NAME.log
stage() {
  local run=$1 name=$2; shift 2
  local base="$LOGS/$run.$name"
  if [ -e "$base.done" ]; then echo "$(date '+%F %T')  $run  $name: already done"; return 0; fi
  echo "$(date '+%F %T')  $run  $name: started (log: $base.log)"
  local t0=$SECONDS
  if "$@" > "$base.log" 2>&1 9>&-; then
    touch "$base.done"
    echo "$(date '+%F %T')  $run  $name: done in $(( (SECONDS - t0) / 60 )) min"
  else
    echo "$(date '+%F %T')  $run  $name: FAILED, see $base.log"
    return 1
  fi
}

failed=()
for seed in $SEEDS; do
  for c in $CONFIGS; do
    run="${PREFIX}${c}_s${seed}"
    read -ra flags <<< "${FLAGS[$c]}"
    stage "$run" train $PY scripts/06_grpo.py --run-name "$run" --max-steps "$STEPS" \
        --skip-solved --seed "$seed" "${flags[@]}" &&
    stage "$run" eval $PY scripts/02_eval.py --tag "$run" --model outputs/sft_merged \
        --lora "outputs/$run/final" --max-tokens 2048 \
        --settings zs_think_greedy zs_think_sample8 "${EVAL_EXTRA[@]}" &&
    stage "$run" regression $PY scripts/07_regression_eval.py --tag "$run" --model outputs/sft_merged \
        --lora "outputs/$run/final" "${REG_EXTRA[@]}" ||
    failed+=("$run")
    # refresh the tables after every run, so partial results are readable any time
    $PY scripts/09_summarize_sweep.py --prefix "$PREFIX" > "$LOGS/${PREFIX}summary.log" 2>&1 9>&- ||
      echo "summary failed, see $LOGS/${PREFIX}summary.log"
  done
done

echo; cat "$LOGS/${PREFIX}summary.log"
if [ ${#failed[@]} -gt 0 ]; then echo "FAILED runs: ${failed[*]} (rerun this script to retry)"; exit 1; fi
