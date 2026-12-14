#!/bin/zsh
# Inkling 2 Mini on the 2,000 CSV prompts, all three phases running side by side (each resumes if restarted).
#   1. two one-shot runs at once (Mini on Modal, no repairs, no retries); writes phase1.done when both finish
#   2. Sol reviews a prompt as soon as both its one-shots exist: picks the better (picture + commands), lists
#      every fix; a resting Codex pauses new reviews 15 min; writes review.done at the end
#   3. Mini on Modal rebuilds a prompt as soon as its review exists, once, from Sol's fixes
# Start detached (from the repo root):  nohup zsh pipeline/mini/run_all.sh > /dev/null 2>&1 &
# Stop:            pkill -f mini/run_all.sh; pkill -f csv-mini2/one-shot; pkill -f pipeline.mini.phases
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/../env.sh"
M=$DATA/csv-mini2
LOG=$M/run_all.log
say() { echo "$(date '+%H:%M') $*" >> $LOG; }
PY=(uv run -q --no-project --python 3.12 --with numpy python)
SHOT_WORKERS=${SHOT_WORKERS:-96}  # 2 x 96 + 32 rebuilds ~ 4 copies x 64 open calls
# Reviews may use all of Codex (lead, Dec 7): no daily call cap, 4 calls at once; real usage limits still pause.
export SUBS_CODEX_DAILY=100000 SUBS_CODEX_PARALLEL=12 SUBS_LIMIT_REST_MINUTES=15

say "started: one-shots (2 runs x $SHOT_WORKERS), Sol reviews and Mini rebuilds follow along"
(
  for k in 1 2; do
    $PY -m worlds.gen.item_teach --prompts $DATA/csv-rebuild/prompts.jsonl --env-file .env \
      --provider modal-inkling --repairs 0 --critiques 0 --workers $SHOT_WORKERS --out $M/one-shot-$k > $M/one-shot-$k.out 2>&1 &
  done
  wait
  touch $M/phase1.done
  say "phase 1 done (both one-shot runs); reviews and rebuilds keep going"
) &
$PY -m pipeline.mini.phases review --follow --workers 12 >> $M/review.out 2>&1 &
$PY -m pipeline.mini.phases rebuild --follow --workers 32 >> $M/rebuild.out 2>&1 &
wait
say "all three phases done"
