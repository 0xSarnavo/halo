"""Draw the item gallery's missing list pictures on Modal CPUs, not on the Mac.

    # 1. a gallery build notes the pictures it lacks in $ITEMS_DATA/gallery/thumb-jobs.jsonl (it says so on its last line)
    GALLERY_THUMBS=modal GALLERY_WORKERS=2 nice -n 15 uv run -q --no-project --python 3.12 \
        --with numpy python -m pipeline.gallery.build
    # 2. draw them (from the repo root); PNGs land in $ITEMS_DATA/gallery/thumbs/ under the names the manifest already uses
    modal run pipeline/modal_jobs/gallery_thumbs.py                   # all jobs
    modal run pipeline/modal_jobs/gallery_thumbs.py --limit 40        # a quick try first

The drawing code is pipeline/gallery/thumbs.py, the same file build.py uses, and our `worlds/` package is mounted
read-only, so a picture drawn here has the same pixels and file name as one drawn locally. Jobs already drawn
are skipped, so a stopped run can just be started again. A small build (under GALLERY_LOCAL_MAX missing
pictures, default 300) draws locally and never needs this.
"""
import json
import os
import time
from pathlib import Path

import modal

# The rule of pipeline/paths.py, inline: Modal re-imports this file alone in the container.
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
DATA = Path(os.environ.get("ITEMS_DATA") or REPO.parent / "runs").expanduser()
WORLDS = REPO / "worlds"
THUMBS = DATA / "gallery" / "thumbs"
JOBS = DATA / "gallery" / "thumb-jobs.jsonl"

app = modal.App("halo-gallery-thumbs")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.5.5")  # the version the local build uses
    .env({"PYTHONPATH": "/opt/proj"})
    .add_local_dir(WORLDS, "/opt/proj/worlds", ignore=["**/__pycache__", "site/node_modules", "tests"])
    .add_local_file(REPO / "pipeline/gallery/thumbs.py", "/opt/proj/thumbs.py")
)


@app.function(image=image, cpu=1.0, memory=1024, timeout=20 * 60, max_containers=50)
def draw_batch(jobs: list[dict]) -> list[tuple[str, bytes | None, str]]:
    """[(file name, PNG bytes or None, error)] for every look of every job."""
    from thumbs import block_name, draw_job

    out = []
    for job in jobs:
        try:
            pngs = draw_job(job)
            out += [(name, png, "") for name, png in pngs]
            if not pngs:
                out.append((job["name"], None, "no blocks"))
        except Exception as err:  # one broken item must not stop the batch
            out += [(job["name"] if look == "poly" else block_name(job["name"]), None, repr(err)) for look in job["want"]]
    return out


@app.local_entrypoint()
def main(jobs: str = str(JOBS), batch: int = 40, limit: int = 0):
    rows = [json.loads(line) for line in Path(jobs).read_text().splitlines() if line.strip()]
    todo = []
    for row in rows:  # skip looks already drawn (a rerun, or a local build drew them meanwhile)
        want = [look for look in row["want"]
                if not (THUMBS / (row["name"] if look == "poly" else row["name"].replace(".png", ".b.png"))).exists()]
        if want:
            todo.append({**row, "want": want})
    todo = todo[:limit] if limit else todo
    batches = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    print(f"{len(rows)} jobs in {jobs}, {len(todo)} to draw ({sum(len(j['want']) for j in todo)} pictures) in {len(batches)} batches")
    THUMBS.mkdir(parents=True, exist_ok=True)
    start, written, failed = time.time(), 0, []
    for k, result in enumerate(draw_batch.map(batches, order_outputs=False), 1):
        for name, png, err in result:
            if png is None:
                failed.append((name, err))
                continue
            tmp = THUMBS / f".{name}.modal.tmp"
            tmp.write_bytes(png)
            tmp.replace(THUMBS / name)
            written += 1
        if k % 20 == 0 or k == len(batches):
            print(f"  {k}/{len(batches)} batches, {written} pictures written, {time.time() - start:.0f} s")
    print(f"done: {written} pictures written, {len(failed)} not drawn")
    for name, err in failed[:20]:
        print(f"  {name}: {err}")
