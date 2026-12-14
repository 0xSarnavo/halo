#!/usr/bin/env bash
# One wave of the CSV rebuild, one stage at a time:  bash pipeline/csv_rebuild/run_wave.sh <pilot|wave1|wave2> <stage>
#   makers  Mistral x4 (live; the batch API needs billing on, see PLAN.md), Muse x1, GPT-6 Luna x1 (3 processes)
#   judge   Opus blind review, all candidates of a prompt in one call
#   checks  pilot only: Opus one picture per call, Luna as a second judge (gate 4)
#   pick    final.jsonl, groups.jsonl, pairs.jsonl, weak.txt, report.json (code only)
#   fixtest pilot only: the Muse-critic fix pass on a few score-3 picks, to prove the path (not judged)
#   page    the local review page <wave>.html
# Everything runs from the repo root; outputs go to $ITEMS_DATA/csv-rebuild. Keys come from the repo's .env.
set -euo pipefail
W=${1:?wave}; STAGE=${2:?stage}
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/../env.sh"
R=$DATA/csv-rebuild
PY="uv run -q --no-project --python 3.12 --with numpy python"
export SUBS_CLAUDE_DAILY=${SUBS_CLAUDE_DAILY:-3000} SUBS_CODEX_DAILY=${SUBS_CODEX_DAILY:-2000}
mkdir -p $R/cand $R/logs
CANDS="--cand m1=$R/cand/mistral-1 --cand m2=$R/cand/mistral-2 --cand m3=$R/cand/mistral-3 --cand m4=$R/cand/mistral-4
       --cand muse=$R/cand/meta-1 --cand luna=$R/cand/luna-1a,$R/cand/luna-1b,$R/cand/luna-1c"

case $STAGE in
makers)
  for k in 1 2 3 4; do
    $PY -m pipeline.csv_rebuild.run_maker --prompts $R/waves/$W.c$k.jsonl --out $R/cand/mistral-$k --provider mistral \
        --critiques 0 --workers ${MISTRAL_WORKERS:-8} --env-file .env > $R/logs/mistral-$k.$W.out 2>&1 &
  done
  MUSE=$R/waves/$W.c2.jsonl   # wave 2: only the weak ids (PLAN.md, scale table)
  $PY -m pipeline.csv_rebuild.run_maker --prompts $MUSE --out $R/cand/meta-1 --provider meta --critiques 0 --workers 16 \
      --env-file .env > $R/logs/meta-1.$W.out 2>&1 &
  python3 -c "import sys; L=open(sys.argv[1]).read().splitlines(); [open(f'{sys.argv[2]}{c}.jsonl','w').write(chr(10).join(L[k::3])+chr(10)) for k,c in enumerate('abc')]" $R/waves/$W.c3.jsonl $R/waves/$W.luna-
  for part in a b c; do
    $PY -m pipeline.csv_rebuild.run_maker --prompts $R/waves/$W.luna-$part.jsonl --out $R/cand/luna-1$part --provider codex \
        --model gpt-6-luna --critiques 0 > $R/logs/luna-1$part.$W.out 2>&1 &
  done
  wait
  $PY -m worlds.gen.subs status ;;
judge)
  $PY -m pipeline.csv_rebuild.judge_candidates --prompts $R/prompts.jsonl --wave $W --out $R $CANDS --tag opus --workers 3 ${COMPLETE:+--complete} ;;
checks)
  $PY -m pipeline.csv_rebuild.judge_candidates --prompts $R/prompts.jsonl --wave $W --out $R $CANDS --tag opus-single --single --workers 4 ${COMPLETE:+--complete} &
  $PY -m pipeline.csv_rebuild.judge_candidates --prompts $R/prompts.jsonl --wave $W --out $R $CANDS --tag luna --provider codex --workers 3 ${COMPLETE:+--complete} &
  wait ;;
pick)
  PYTHONDONTWRITEBYTECODE=1 python3 -m pipeline.csv_rebuild.pick_and_pairs --prompts $R/prompts.jsonl --wave $W --out $R $CANDS \
      --judge $R/judge-opus.jsonl ;;
fixtest)
  head -n ${FIX_N:-5} $R/weak3.txt > $R/fix-ids.txt
  $PY -m pipeline.csv_rebuild.fix_prompts --rebuild $R --ids $R/fix-ids.txt --critic-provider meta --critic-model muse-spark-1.3 --env-file .env
  for f in $R/fix/prompts-*.jsonl; do
    m=$(basename $f .jsonl); m=${m#prompts-}
    $PY -m pipeline.csv_rebuild.run_maker --prompts $f --out $R/cand/fix-$m --provider $m --critiques 0 --workers 8 --env-file .env \
        $( [ $m = codex ] && echo --model gpt-6-luna )
  done ;;
page)
  $PY -m pipeline.csv_rebuild.review_page --rebuild $R --wave $W ;;
*) echo "unknown stage $STAGE"; exit 1 ;;
esac
