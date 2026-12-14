#!/usr/bin/env bash
# The full CSV rebuild after the pilot (approved Dec 6): wave 1 (450), an automatic gate check, wave 2 (1,499),
# the second review of wave 2's weak prompts, the fix pass on score-3 picks, final pick, pages.
#
# Mistral through Vibe (the lead's Pro login): 4 runs x 4 at once. A prompt Vibe could not do (an error twice, or
# Vibe limited) falls back to the Mistral API, live. No batch API (blocked).
# Restartable: item_teach skips done ids, the judge skips judged ids, and a finished stage leaves state/<name>.done.
# Run detached (it outlives the shell):
#   perl -MPOSIX -e 'setsid; exec @ARGV' nohup bash pipeline/csv_rebuild/full_run.sh >> "$ITEMS_DATA/csv-rebuild/logs/full_run.out" 2>&1 &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/../env.sh"
R=$DATA/csv-rebuild
PY="uv run -q --no-project --python 3.12 --with numpy python"
export SUBS_CLAUDE_DAILY=${SUBS_CLAUDE_DAILY:-4000} SUBS_CODEX_DAILY=${SUBS_CODEX_DAILY:-2000}
export SUBS_VIBE_DAILY=${SUBS_VIBE_DAILY:-12000} SUBS_VIBE_PARALLEL=4 SUBS_CODEX_PARALLEL=2
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $R/state $R/logs
STATE=$R/state
log() { echo "$(date '+%F %T') $*"; }
isdone() { [ -e $STATE/$1.done ]; }
mark() { touch $STATE/$1.done; log "done: $1"; }
alive() { for p in "$@"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }

M_CANDS="--cand m1=$R/cand/mistral-1 --cand m2=$R/cand/mistral-2 --cand m3=$R/cand/mistral-3 --cand m4=$R/cand/mistral-4"
ALL_CANDS="$M_CANDS --cand muse=$R/cand/meta-1 --cand luna=$R/cand/luna-1a,$R/cand/luna-1b,$R/cand/luna-1c"
FIX_CANDS="--cand fix-vibe=$R/cand/fix-vibe --cand fix-mistral=$R/cand/fix-mistral --cand fix-meta=$R/cand/fix-meta --cand fix-codex=$R/cand/fix-codex"
JUDGES() { for f in $R/judge-opus.jsonl $R/judge-opus-2.jsonl $R/judge-opus-3.jsonl; do [ -e $f ] && echo "--judge $f"; done; }

mistral() {  # $1 prompts file, $2 candidate k, $3 log: Vibe, Vibe again for the lost ones, then the API for the rest
  local args="--prompts $1 --out $R/cand/mistral-$2 --critiques 0 --env-file .env"
  $PY -m pipeline.csv_rebuild.run_maker $args --provider vibe --workers 4 >> $3 2>&1
  $PY -m pipeline.csv_rebuild.run_maker $args --provider vibe --workers 4 >> $3 2>&1
  $PY -m pipeline.csv_rebuild.run_maker $args --provider mistral --workers 8 >> $3 2>&1
}
muse() {  # $1 prompts file, $2 log
  $PY -m pipeline.csv_rebuild.run_maker --prompts $1 --out $R/cand/meta-1 --provider meta --critiques 0 --workers 16 --env-file .env >> $2 2>&1
  $PY -m pipeline.csv_rebuild.run_maker --prompts $1 --out $R/cand/meta-1 --provider meta --critiques 0 --workers 16 --env-file .env >> $2 2>&1
}
luna() {  # $1 prompts file, $2 part a|b|c, $3 log
  for _ in 1 2; do
    $PY -m pipeline.csv_rebuild.run_maker --prompts $1 --out $R/cand/luna-1$2 --provider codex --model gpt-6-luna --critiques 0 \
        --workers 2 >> $3 2>&1
  done
}
split3() {  # $1 prompts file -> $2a.jsonl $2b.jsonl $2c.jsonl
  python3 -c "import sys; L=open(sys.argv[1]).read().splitlines(); [open(f'{sys.argv[2]}{c}.jsonl','w').write(''.join(x+chr(10) for x in L[k::3])) for k,c in enumerate('abc')]" $1 $2
}
only() {  # $1 prompts file, $2 ids file -> stdout: the prompts whose id is listed
  python3 -c "import sys,json; ids=set(open(sys.argv[2]).read().split()); [print(l.rstrip()) for l in open(sys.argv[1]) if l.strip() and json.loads(l)['id'] in ids]" $1 $2
}
judge() {  # $1 wave, $2 tag, rest: candidate and other args
  local w=$1 tag=$2; shift 2
  $PY -m pipeline.csv_rebuild.judge_candidates --prompts $R/prompts.jsonl --wave $w --out $R --tag $tag --workers 4 "$@" >> $R/logs/judge-$tag.$w.out 2>&1
}
judge_while() {  # judge as items land while the given maker pids live, then once over everything; $1 wave, $2 tag, $3 cands, pids after --
  local w=$1 tag=$2 cands=$3; shift 4
  while alive "$@"; do judge $w $tag $cands --complete; sleep 60; done
  wait "$@" 2>/dev/null
  judge $w $tag $cands
}
pick() { python3 -m pipeline.csv_rebuild.pick_and_pairs --prompts $R/prompts.jsonl --out $R $ALL_CANDS $FIX_CANDS $(JUDGES) \
           --critics $R/fix/critic.jsonl > $R/logs/pick.out 2>&1 || { log "PICK FAILED"; cat $R/logs/pick.out; exit 4; }; }
gates() { python3 -m pipeline.csv_rebuild.gates --rebuild $R --wave $1 --since "$(cat $STATE/$1.start 2>/dev/null || echo 2026-12-06)" > /dev/null
          $PY -m pipeline.csv_rebuild.review_page --rebuild $R --wave $1 >> $R/logs/page.out 2>&1; }

# ---------------- wave 1: Mistral x4 (Vibe), Muse x1, Luna x1, Opus review as items land
if ! isdone wave1.judge; then
  [ -e $STATE/wave1.start ] || date -u +%FT%T > $STATE/wave1.start
  log "wave 1 makers"
  pids=()
  for k in 1 2 3 4; do mistral $R/waves/wave1.c$k.jsonl $k $R/logs/mistral-$k.wave1.out & pids+=($!); done
  muse $R/waves/wave1.c2.jsonl $R/logs/meta-1.wave1.out & pids+=($!)
  split3 $R/waves/wave1.c3.jsonl $R/waves/wave1.luna-
  for part in a b c; do luna $R/waves/wave1.luna-$part.jsonl $part $R/logs/luna-1$part.wave1.out & pids+=($!); done
  judge_while wave1 opus "$ALL_CANDS" -- "${pids[@]}"
  mark wave1.judge
fi
pick; gates wave1; log "wave 1 gates: $R/gates-wave1.json"

# ---------------- the gate check: gates 1-4 and 6 must pass (gate 5, the lead's blind check, does not block)
python3 - $R/gates-wave1.json <<'EOF' || { log "STOP: wave 1 gates failed (see gates-wave1.json)"; touch $R/state/STOPPED; exit 3; }
import json, sys
g = json.load(open(sys.argv[1]))["gates"]
bad = [k for k in ("1_valid", "2_quality", "3_spread", "4_judge", "6_cost_speed") if g[k].get("pass") is False]
bad += ["3_spread (stop rule)"] if g["3_spread"].get("stop") else []
print("gates failed:", bad or "none")
sys.exit(1 if bad else 0)
EOF
# The maker mix rule (PLAN.md): a maker with over 30% of wave 1's picks gets every wave 2 prompt; Mistral drops to 3.
read MUSE_ALL LUNA_ALL K <<<"$(python3 -c "
import json; g=json.load(open('$R/gates-wave1.json'))['picks']; n=max(1,g['picked']); k=g['kept_by']
m, l = k['muse']/n > 0.30, k['luna']/n > 0.30
print(int(m), int(l), 3 if (m or l) else 4)")"
log "wave 2 mix: muse on all $MUSE_ALL, luna on all $LUNA_ALL, mistral x$K"
LOW=$(python3 -c "
import json; ids={json.loads(l)['id'] for l in open('$R/prompts.jsonl') if json.loads(l)['wave']=='wave1'}
o=[json.loads(l) for l in open('$R/judge-opus.jsonl')]; print(sum(max(v['score'] for v in r['verdicts'].values())<=2 for r in o if r['id'] in ids))")
log "picture A/B: $LOW wave 1 prompts where every item scored 2 or less (the A/B needs 40; under that it is skipped)"

# ---------------- wave 2, first pass: Mistral xK on every prompt (+ Muse / Luna on all if the mix rule says so)
W2_CANDS="--cand m1=$R/cand/mistral-1 --cand m2=$R/cand/mistral-2 --cand m3=$R/cand/mistral-3"
[ "$K" = 4 ] && W2_CANDS="$W2_CANDS --cand m4=$R/cand/mistral-4"
[ "$MUSE_ALL" = 1 ] && W2_CANDS="$W2_CANDS --cand muse=$R/cand/meta-1"
[ "$LUNA_ALL" = 1 ] && W2_CANDS="$W2_CANDS --cand luna=$R/cand/luna-1a,$R/cand/luna-1b,$R/cand/luna-1c"
if ! isdone wave2.judge; then
  [ -e $STATE/wave2.start ] || date -u +%FT%T > $STATE/wave2.start
  log "wave 2 makers (first pass)"
  pids=()
  for k in $(seq 1 $K); do mistral $R/waves/wave2.c$k.jsonl $k $R/logs/mistral-$k.wave2.out & pids+=($!); done
  [ "$MUSE_ALL" = 1 ] && { muse $R/waves/wave2.c2.jsonl $R/logs/meta-1.wave2.out & pids+=($!); }
  if [ "$LUNA_ALL" = 1 ]; then
    split3 $R/waves/wave2.c3.jsonl $R/waves/wave2.luna-
    for part in a b c; do luna $R/waves/wave2.luna-$part.jsonl $part $R/logs/luna-1$part.wave2.out & pids+=($!); done
  fi
  judge_while wave2 opus "$W2_CANDS" -- "${pids[@]}"
  mark wave2.judge
fi

# ---------------- wave 2, weak prompts (best <= 3): Muse x1 on all of them, Luna x1 on the weakest 400; second review
if ! isdone wave2.review2; then
  python3 - $R <<'EOF'
import json, random, sys
R = sys.argv[1]
ids = [json.loads(l)["id"] for l in open(f"{R}/prompts.jsonl") if json.loads(l)["wave"] == "wave2"]
o = {json.loads(l)["id"]: json.loads(l) for l in open(f"{R}/judge-opus.jsonl")}
best = {i: max(v["score"] for v in o[i]["verdicts"].values()) for i in ids if i in o}
no_item = [i for i in ids if i not in o]  # no valid Mistral item at all: weakest of all
weak = no_item + [i for i in ids if i in best and best[i] <= 3]
order = sorted(weak, key=lambda i: (best.get(i, 0), random.Random(f"20261206:{i}").random()))
open(f"{R}/wave2-weak.txt", "w").write("".join(i + "\n" for i in weak))
open(f"{R}/wave2-weakest.txt", "w").write("".join(i + "\n" for i in order[:400]))
print(f"wave 2: {len(weak)} weak prompts ({len(no_item)} with no valid Mistral item), {min(400, len(weak))} get Luna")
EOF
  log "wave 2 weak makers"
  pids=()
  if [ "$MUSE_ALL" != 1 ]; then only $R/waves/wave2.c2.jsonl $R/wave2-weak.txt > $R/waves/wave2.muse.jsonl
    muse $R/waves/wave2.muse.jsonl $R/logs/meta-1.wave2.out & pids+=($!); fi
  if [ "$LUNA_ALL" != 1 ]; then only $R/waves/wave2.c3.jsonl $R/wave2-weakest.txt > $R/waves/wave2.weakest.jsonl
    split3 $R/waves/wave2.weakest.jsonl $R/waves/wave2.luna-
    for part in a b c; do luna $R/waves/wave2.luna-$part.jsonl $part $R/logs/luna-1$part.wave2.out & pids+=($!); done; fi
  [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
  log "wave 2 second review"
  judge wave2 opus-2 $ALL_CANDS --only $R/wave2-weak.txt
  mark wave2.review2
fi
pick; gates wave2; log "wave 2 gates: $R/gates-wave2.json"

# ---------------- fix pass: score-3 picks of every wave; Muse names the problems, the item's own maker revises once
if ! isdone fix; then
  python3 -c "import json; [print(json.loads(l)['id']) for l in open('$R/final.jsonl') if json.loads(l)['judge']['score']==3]" > $R/fix-ids.txt
  if [ ! -e $STATE/fix.critic.done ]; then
    log "fix pass: $(wc -l < $R/fix-ids.txt) score-3 picks, Muse critic"
    rm -f $R/fix/critic.jsonl
    $PY -m pipeline.csv_rebuild.fix_prompts --rebuild $R --ids $R/fix-ids.txt --critic-provider meta --critic-model muse-spark-1.3 \
        --workers 8 --env-file .env >> $R/logs/fix.out 2>&1 && touch $STATE/fix.critic.done
  fi
  pids=()
  for f in $R/fix/prompts-*.jsonl; do
    [ -e "$f" ] || continue
    m=$(basename $f .jsonl); m=${m#prompts-}
    case $m in
      vibe) ( for _ in 1 2; do $PY -m pipeline.csv_rebuild.run_maker --prompts $f --out $R/cand/fix-vibe --provider vibe --critiques 0 --workers 4 --env-file .env; done
              $PY -m pipeline.csv_rebuild.run_maker --prompts $f --out $R/cand/fix-vibe --provider mistral --critiques 0 --workers 8 --env-file .env ) >> $R/logs/fix.out 2>&1 & pids+=($!) ;;
      codex) $PY -m pipeline.csv_rebuild.run_maker --prompts $f --out $R/cand/fix-codex --provider codex --model gpt-6-luna --critiques 0 --workers 2 >> $R/logs/fix.out 2>&1 & pids+=($!) ;;
      *) $PY -m pipeline.csv_rebuild.run_maker --prompts $f --out $R/cand/fix-$m --provider $m --critiques 0 --workers 8 --env-file .env >> $R/logs/fix.out 2>&1 & pids+=($!) ;;
    esac
  done
  [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
  log "fix pass: third review (old and revised items together)"
  for w in pilot wave1 wave2; do judge $w opus-3 $ALL_CANDS $FIX_CANDS --only $R/fix-ids.txt; done
  mark fix
fi
pick
for w in pilot wave1 wave2; do gates $w; done
$PY -m worlds.gen.subs status
log "ALL DONE"
touch $STATE/ALL_DONE
