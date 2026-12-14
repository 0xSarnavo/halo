#!/bin/zsh
# Phase 1 completion: Mini makes every failed one-shot again (no rounding, no fixing) until both runs have a valid item
# for all 2,000 prompts, or 6 passes. item_teach --retry-failed moves each failed row to failed.jsonl (kept for GRPO)
# and makes the prompt again. Retries get a 32k answer budget: most empty or cut-off answers ran out of 16k thinking. Then phase1.done; Sol reviews (both one-shots valid) follow; rebuilds run later in one burst.
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/../env.sh"
M=$DATA/csv-mini2
say() { echo "$(date '+%H:%M') $*" >> $M/run_all.log; }
valid() { python3 -c "import json,sys;print(sum(1 for l in open(sys.argv[1]) if l.strip() and json.loads(l).get('item')))" $M/one-shot-$1/rows.jsonl; }
for pass in 1 2 3 4 5 6; do
  [ "$(valid 1)" -ge 2000 ] && [ "$(valid 2)" -ge 2000 ] && break
  say "retry pass $pass: run 1 valid $(valid 1), run 2 valid $(valid 2)"
  for k in 1 2; do
    uv run -q --no-project --python 3.12 --with numpy python -m worlds.gen.item_teach --prompts $DATA/csv-rebuild/prompts.jsonl \
      --env-file .env --provider modal-inkling --repairs 0 --critiques 0 --retry-failed --max-tokens 32000 --workers 96 --out $M/one-shot-$k >> $M/one-shot-$k.out 2>&1 &
  done
  wait
done
touch $M/phase1.done
say "phase 1 complete: run 1 valid $(valid 1)/2000, run 2 valid $(valid 2)/2000 (failed tries kept in one-shot-*/failed.jsonl)"
