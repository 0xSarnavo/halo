#!/bin/zsh
# Fill the CSV candidates to 2,000 valid (lead, Dec 7): Mistral Large 4 tries 1-4 (Vibe, then the API for what Vibe
# loses) and Muse Spark 1.3 (Meta API) on every prompt. Failed tries move to failed.jsonl (kept) via --retry-failed.
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/../env.sh"
R=$DATA/csv-rebuild; P=$R/prompts.jsonl
PY=(uv run -q --no-project --python 3.12 --with numpy python -m pipeline.csv_rebuild.run_maker)
valid() { python3 -c "import json;print(sum(1 for l in open('$1/rows.jsonl') if l.strip() and json.loads(l).get('item')))"; }
(
  for k in 1 2 3 4; do
    for pass in 1 2 3; do
      [ "$(valid $R/cand/mistral-$k)" -ge 2000 ] && break
      $PY --prompts $P --out $R/cand/mistral-$k --critiques 0 --env-file .env --retry-failed --provider vibe --workers 2 >> $R/logs/fill-mistral.out 2>&1
    done
    [ "$(valid $R/cand/mistral-$k)" -ge 2000 ] || $PY --prompts $P --out $R/cand/mistral-$k --critiques 0 --env-file .env --retry-failed --provider mistral --workers 2 >> $R/logs/fill-mistral.out 2>&1
    echo "$(date '+%H:%M') mistral-$k valid $(valid $R/cand/mistral-$k)/2000" >> $R/logs/fill.log
  done
) &
(
  for pass in 1 2 3; do
    [ "$(valid $R/cand/meta-1)" -ge 2000 ] && break
    $PY --prompts $P --out $R/cand/meta-1 --provider meta --critiques 0 --env-file .env --retry-failed --workers 16 >> $R/logs/fill-meta.out 2>&1
    echo "$(date '+%H:%M') muse pass $pass: valid $(valid $R/cand/meta-1)/2000" >> $R/logs/fill.log
  done
) &
wait
echo "$(date '+%H:%M') fill done" >> $R/logs/fill.log
