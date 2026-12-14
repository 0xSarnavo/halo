#!/usr/bin/env bash
# Copy the Gaussian-colour GLBs of every row in <out>/rows.jsonl from the halo-runs volume into <out>/glb/, skipping
# ones already there. Resumable. 8 copies at once: each `modal volume get` spends a few seconds starting up for a
# ~2 MB file, so one at a time was ~6 files a minute with the link mostly idle.
#   bash pipeline/modal_jobs/gen3d/fetch_glbs.sh "$ITEMS_DATA/csv-rebuild/gen3d-trellis" trellis-text-xlarge-csv [parallel]
set -u
out="$1"; sub="$2"; par="${3:-8}"
mkdir -p "$out/glb"
export out sub
python3 -c "import json,sys; [print(json.loads(l)['id']) for l in open(sys.argv[1]) if l.strip()]" "$out/rows.jsonl" |
  while read -r id; do [ -s "$out/glb/$id.glb" ] || echo "$id"; done |
  xargs -P "$par" -I{} sh -c 'modal volume get --force halo-runs "gen3d/$sub/{}.glb" "$out/glb/{}.glb.part" >/dev/null 2>&1 \
    && mv "$out/glb/{}.glb.part" "$out/glb/{}.glb" || { rm -f "$out/glb/{}.glb.part"; echo "failed {}"; }'
echo "done: $(ls "$out/glb" | grep -c '\.glb$') GLBs"
