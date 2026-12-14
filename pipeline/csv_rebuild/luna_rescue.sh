#!/usr/bin/env bash
# Codex rested for an hour during wave 2's weak-prompt stage (a usage-limit message at 05:20 UTC, Dec 7), so Luna
# made only 6 of its 129 wave 2 items and none of the 7 fix-pass revisions of Luna picks. This runs them after the
# rest, judges those prompts again with every candidate in one call (judge-opus-4.jsonl; later judge files win in
# pick_and_pairs), then rebuilds the pick, the gates and the pages. Restartable, like full_run.sh.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/../env.sh"
R=$DATA/csv-rebuild
PY="uv run -q --no-project --python 3.12 --with numpy python"
export SUBS_CLAUDE_DAILY=${SUBS_CLAUDE_DAILY:-4000} SUBS_CODEX_DAILY=${SUBS_CODEX_DAILY:-2000} SUBS_CODEX_PARALLEL=2
export PYTHONDONTWRITEBYTECODE=1
log() { echo "$(date '+%F %T') $*"; }
ALL_CANDS="--cand m1=$R/cand/mistral-1 --cand m2=$R/cand/mistral-2 --cand m3=$R/cand/mistral-3 --cand m4=$R/cand/mistral-4
           --cand muse=$R/cand/meta-1 --cand luna=$R/cand/luna-1a,$R/cand/luna-1b,$R/cand/luna-1c"
FIX_CANDS="--cand fix-vibe=$R/cand/fix-vibe --cand fix-mistral=$R/cand/fix-mistral --cand fix-meta=$R/cand/fix-meta --cand fix-codex=$R/cand/fix-codex"

log "Luna rescue: wave 2 weakest and the fix-pass revisions of Luna picks"
pids=()
for part in a b c; do
  ( for _ in 1 2; do $PY -m pipeline.csv_rebuild.run_maker --prompts $R/waves/wave2.luna-$part.jsonl --out $R/cand/luna-1$part \
        --provider codex --model gpt-6-luna --critiques 0 --workers 2; done ) >> $R/logs/luna-1$part.wave2.out 2>&1 & pids+=($!)
done
( for _ in 1 2; do $PY -m pipeline.csv_rebuild.run_maker --prompts $R/fix/prompts-codex.jsonl --out $R/cand/fix-codex --provider codex \
      --model gpt-6-luna --critiques 0 --workers 2; done ) >> $R/logs/fix.out 2>&1 & pids+=($!)
wait "${pids[@]}"

python3 - $R <<'EOF'
import json, sys
R = sys.argv[1]
read = lambda p: [json.loads(l) for l in open(p) if l.strip()]
weak = set(open(f"{R}/wave2-weak.txt").read().split())
luna = {r["id"] for part in "abc" for r in read(f"{R}/cand/luna-1{part}/rows.jsonl")}
fix = {r["id"] for r in read(f"{R}/cand/fix-codex/rows.jsonl")} if __import__("os").path.exists(f"{R}/cand/fix-codex/rows.jsonl") else set()
done2 = {r["id"] for r in read(f"{R}/judge-opus-2.jsonl")}
judged2_luna = {r["id"] for r in read(f"{R}/judge-opus-2.jsonl") if "luna" in r["verdicts"]}
ids = sorted((weak & luna) - judged2_luna | fix)
open(f"{R}/rescue-ids.txt", "w").write("".join(i + "\n" for i in ids))
print(f"{len(ids)} prompts to judge again")
EOF
log "fourth review"
for w in pilot wave1 wave2; do
  $PY -m pipeline.csv_rebuild.judge_candidates --prompts $R/prompts.jsonl --wave $w --out $R --tag opus-4 --workers 4 $ALL_CANDS $FIX_CANDS \
      --only $R/rescue-ids.txt >> $R/logs/judge-opus-4.out 2>&1
done
J=""; for f in $R/judge-opus.jsonl $R/judge-opus-2.jsonl $R/judge-opus-3.jsonl $R/judge-opus-4.jsonl; do [ -e $f ] && J="$J --judge $f"; done
python3 -m pipeline.csv_rebuild.pick_and_pairs --prompts $R/prompts.jsonl --out $R $ALL_CANDS $FIX_CANDS $J --critics $R/fix/critic.jsonl > $R/logs/pick.out 2>&1 \
  || { log "PICK FAILED"; cat $R/logs/pick.out; exit 4; }
for w in pilot wave1 wave2; do
  python3 -m pipeline.csv_rebuild.gates --rebuild $R --wave $w --since "$(cat $R/state/$w.start 2>/dev/null || echo 2026-12-06T12:00)" > /dev/null
  $PY -m pipeline.csv_rebuild.review_page --rebuild $R --wave $w >> $R/logs/page.out 2>&1
done
log "RESCUE DONE"
