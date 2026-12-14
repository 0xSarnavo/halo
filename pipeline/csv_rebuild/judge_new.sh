#!/bin/zsh
# Claude Opus judges the CSV prompts that got new candidates on Dec 7 (Muse Spark 1.3 filled to 2,000; 6 Mistral
# refills), the same blind all-in-one way as before: every candidate of the prompt in one call, tag opus-fill.
# Judging runs as Muse items land, then once over everything; then the pick and pairs are rebuilt with this file
# last (later judge files win), after backing up final/groups/pairs. The judge never writes or fixes items.
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/../env.sh"
R=$DATA/csv-rebuild
log() { echo "$(date '+%H:%M') $*" >> $R/logs/judge-fill.log; }
export SUBS_CLAUDE_DAILY=100000 SUBS_CLAUDE_PARALLEL=4 SUBS_LIMIT_REST_MINUTES=15
CANDS=(--cand m1=$R/cand/mistral-1 --cand m2=$R/cand/mistral-2 --cand m3=$R/cand/mistral-3 --cand m4=$R/cand/mistral-4
       --cand muse=$R/cand/meta-1 --cand luna=$R/cand/luna-1a,$R/cand/luna-1b,$R/cand/luna-1c)
todo() {  # prompts whose Muse item (or Mistral refill) has no Opus verdict yet
  python3 - "$R" <<'PY'
import json, sys
from pathlib import Path
R = Path(sys.argv[1])
jl = lambda p: [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
seen = {}
for f in sorted(R.glob("judge-opus*.jsonl")):
    if "single" in f.name: continue
    for r in jl(f): seen.setdefault(r["id"], set()).update(r["verdicts"])
need = set()
for k, folder in [("muse", "meta-1")] + [(f"m{i}", f"mistral-{i}") for i in range(1, 5)]:
    for r in jl(R / "cand" / folder / "rows.jsonl"):
        if r.get("item") and k not in seen.get(r["id"], set()): need.add(r["id"])
(R / "state" / "judge-fill-ids.txt").write_text("\n".join(sorted(need)) + "\n")
print(len(need))
PY
}
judge() { uv run -q --no-project --python 3.12 --with numpy python -m pipeline.csv_rebuild.judge_candidates --prompts $R/prompts.jsonl \
            --out $R --tag opus-fill --workers 4 --only $R/state/judge-fill-ids.txt $CANDS >> $R/logs/judge-opus-fill.out 2>&1; }
while pgrep -f "csv_rebuild/fill_2000.sh" > /dev/null; do
  n=$(todo); [ "$n" -gt 0 ] && { log "judging $n prompts as items land"; judge; }; sleep 120
done
n=$(todo); log "fill done; final judge pass over $n prompts"; [ "$n" -gt 0 ] && judge
n=$(todo); log "left without a verdict: $n"
mkdir -p $R/backup-before-fill; cp $R/final.jsonl $R/groups.jsonl $R/pairs.jsonl $R/backup-before-fill/
JUDGES=(); for f in $R/judge-opus.jsonl $R/judge-opus-2.jsonl $R/judge-opus-3.jsonl $R/judge-opus-4.jsonl $R/judge-opus-fill.jsonl; do [ -e $f ] && JUDGES+=(--judge $f); done
python3 -m pipeline.csv_rebuild.pick_and_pairs --prompts $R/prompts.jsonl --out $R $CANDS \
  --cand fix-vibe=$R/cand/fix-vibe --cand fix-mistral=$R/cand/fix-mistral --cand fix-meta=$R/cand/fix-meta --cand fix-codex=$R/cand/fix-codex \
  $JUDGES --critics $R/fix/critic.jsonl > $R/logs/pick-fill.out 2>&1 && log "pick and pairs rebuilt (old ones in backup-before-fill/)" || log "PICK FAILED, see logs/pick-fill.out (old files untouched in backup-before-fill/)"
