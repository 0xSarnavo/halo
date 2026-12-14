#!/bin/zsh
# Rebuilds the item gallery ($ITEMS_DATA/gallery) whenever its sources change. Checks every 20 minutes, runs build.py
# under `nice -n 15` with few worker processes, never two builds at once (a lock dir), and logs to
# $ITEMS_DATA/gallery/autobuild.log. A failed build leaves the last good site in place (build.py swaps data in at the end).
# A build draws a few missing list pictures itself; when many are missing it leaves them in thumb-jobs.jsonl and
# its log line says to run `modal run pipeline/modal_jobs/gallery_thumbs.py` (see that file). macOS only (BSD stat).
#
# Start (from the repo root):  nohup zsh pipeline/gallery/autobuild.sh >/dev/null 2>&1 &
# Stop:   kill $(cat "$ITEMS_DATA/gallery/autobuild.pid")
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/../env.sh"
SITE="$DATA/gallery"
LOG="$SITE/autobuild.log"
STATE="$SITE/.autobuild.state"
LOCK="$SITE/.autobuild.lock"
EVERY=${GALLERY_EVERY:-600}      # seconds between checks
WORKERS=${GALLERY_WORKERS:-3}     # build processes; keep the Mac usable
UV=${UV:-uv}

mkdir -p "$SITE"
echo $$ > "$SITE/autobuild.pid"
log() { print -r -- "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$LOG"; }

fingerprint() {
  # mtime and name of every source file that exists; a new or changed file changes the hash
  setopt local_options null_glob
  local files=(
    "$DATA"/item-probe/*/rows.jsonl
    "$DATA"/item-probe/prompts.json
    "$DATA"/csv-rebuild/{final,groups,pairs}.jsonl
    "$DATA"/csv-mini2/one-shot-*/rows.jsonl
    "$DATA"/csv-mini2/{review,rebuild}.jsonl
    "$DATA"/csv-rebuild/gen3d-trellis/rows.jsonl
    "$HERE"/{build.py,index.html,thumbs.py}
  )
  (( ${#files} )) && stat -f '%m %N' $files | sort | shasum | cut -c1-16
}

build() {
  if ! mkdir "$LOCK" 2>/dev/null; then
    local holder=$(cat "$LOCK/pid" 2>/dev/null)
    if [[ -n "$holder" ]] && kill -0 "$holder" 2>/dev/null; then
      log "skip: a build is already running (pid $holder)"; return 1
    fi
    log "removing a stale lock (pid ${holder:-unknown})"
    rm -rf "$LOCK"; mkdir "$LOCK" || return 1
  fi
  echo $$ > "$LOCK/pid"
  local fp="$1" t0=$SECONDS out
  log "build start (sources $fp, $WORKERS workers)"
  (cd "$REPO" && GALLERY_WORKERS=$WORKERS exec nice -n 15 "$UV" run -q --no-project --python 3.12 \
        --with numpy python -m pipeline.gallery.build) > "$SITE/.autobuild.out" 2>&1 &
  BUILD_PID=$!
  wait $BUILD_PID
  local code=$?
  BUILD_PID=""
  out=$(cat "$SITE/.autobuild.out")
  if (( code == 0 )); then
    echo "$fp" > "$STATE"
    log "build done in $((SECONDS - t0)) s: $(print -r -- "$out" | tail -1)"
  else
    log "build FAILED (exit $code) after $((SECONDS - t0)) s; the previous site is kept. Last lines:"
    print -r -- "$out" | tail -8 | sed 's/^/    /' >> "$LOG"
  fi
  rm -rf "$LOCK"
}

log "autobuild started (pid $$, every $EVERY s)"
BUILD_PID=""
stop() {
  if [[ -n "$BUILD_PID" ]]; then pkill -TERM -P "$BUILD_PID" 2>/dev/null; kill "$BUILD_PID" 2>/dev/null; log "stopped the running build"; fi
  rm -rf "$LOCK" "$SITE/autobuild.pid"; log "autobuild stopped"; exit 0
}
trap stop INT TERM
while true; do
  fp=$(fingerprint)
  if [[ "$fp" != "$(cat "$STATE" 2>/dev/null)" ]]; then
    build "$fp"
  fi
  sleep "$EVERY" &
  wait $!
done
