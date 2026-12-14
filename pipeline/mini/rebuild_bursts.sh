#!/bin/zsh
# Inkling Mini rebuilds in bursts (lead, Dec 7): rebuild every reviewed prompt not yet rebuilt, retrying failed rebuilds
# until valid (up to 10 passes, failed tries kept in rebuild-failed.jsonl); then wait until GPT-6 Sol's next batch is in
# (Codex hits its limit again, or all reviews are done) and burst again. Mini on Modal scales to 4 GPUs and back to 0.
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/../env.sh"
M=$DATA/csv-mini2
say() { echo "$(date '+%H:%M') $*" >> $M/run_all.log; }
PY=(uv run -q --no-project --python 3.12 --with numpy python)
pending() {  # reviewed prompts without a valid rebuild, minus ones a full burst already gave up on (rebuild-gaveup.txt)
  python3 -c "
import json, os
ids=lambda p,ok=False:{json.loads(l)['id'] for l in open(p) if l.strip() and (not ok or json.loads(l).get('valid'))}
gave=set(open('$M/rebuild-gaveup.txt').read().split()) if os.path.exists('$M/rebuild-gaveup.txt') else set()
left=ids('$M/review.jsonl')-ids('$M/rebuild.jsonl',True)-gave
print(' '.join(sorted(left)) if '${1:-}'=='ids' else len(left))"; }
burst() {
  for pass in 1 2 3 4 5 6 7 8 9 10; do
    [ "$(pending)" -eq 0 ] && break
    say "rebuild burst pass $pass: $(pending) reviewed prompts without a valid rebuild"
    $PY -m pipeline.mini.phases rebuild --retry-failed --workers 200 >> $M/rebuild.out 2>&1
  done
  [ "$(pending)" -gt 0 ] && pending ids | tr ' ' '\n' >> $M/rebuild-gaveup.txt  # kept as failed tries; one last retry at the end
  say "rebuild burst done; given up after 10 passes so far: $(grep -c . $M/rebuild-gaveup.txt 2>/dev/null || echo 0)"
}
while pgrep -f "pipeline.mini.phases rebuild" > /dev/null; do sleep 30; done  # a burst already running finishes first
burst
while true; do
  pauses=$(grep -c PAUSED $M/review.out)
  # a batch is ready when Sol hits the Codex limit again (a new pause after reviewing) with prompts waiting, or reviews end
  until [ -f $M/review.done ] || { [ "$(grep -c PAUSED $M/review.out)" -gt "$pauses" ] && [ "$(pending)" -gt 0 ]; }; do
    [ "$(pending)" -eq 0 ] && pauses=$(grep -c PAUSED $M/review.out)  # pauses while resting with nothing new don't count
    sleep 60
  done
  say "Sol batch ready ($(grep -c . $M/review.jsonl) reviewed): next rebuild burst"
  burst
  [ -f $M/review.done ] && [ "$(pending)" -eq 0 ] && break
done
rm -f $M/rebuild-gaveup.txt; say "last retry for the ones given up on"; burst
say "all rebuilds done"
