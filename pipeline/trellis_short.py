"""Build checked, short item.v1 candidates from the pinned TRELLIS voxel rows.

    python -m pipeline.trellis_short --out ../runs/trellis-short-run-b

The output is a candidate handoff, not training data until a blind judge scores it.
"""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from worlds.data.blocklist import find_held_out, scan
from worlds.format.schema import has_errors
from worlds.items.format import check_item_voxels

from pipeline.paths import DATA

SOURCES = (
    ("halo-private/item-trellis-csv", "de226c161042d60e04741c88ef310769c58c3ed1",
     DATA / "csv-rebuild/gen3d-trellis/rows.jsonl", "rows.jsonl",
     "457c4e2e73b3d13ce7b94a061a9b570ab7e55987d2a72bf47409010d60cc750a"),
    ("halo-private/item-probe", "ec82261b91fee7015eeeea17284289cf7655bc08",
     DATA / "item-probe/gen3d-blip3d/rows.jsonl", "gen3d-blip3d/rows.jsonl",
     "403668026e0c14fe8c3bc82dd85bcc7e02f9e4571cdac12fb328036342d2b26d"),
)
AXIS_ORDERS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def boxes(cells: dict, grid: int) -> list[tuple]:
    """Maximal same-colour cuboids grown in each axis order from each occupied cell."""
    found = set()
    for cell, block in cells.items():
        for order in AXIS_ORDERS:
            lo, hi = list(cell), list(cell)
            for axis in order:
                for direction in (-1, 1):
                    while True:
                        edge = lo[axis] - 1 if direction < 0 else hi[axis] + 1
                        if not 0 <= edge < grid:
                            break
                        spans = [range(lo[i], hi[i] + 1) if i != axis else (edge,) for i in range(3)]
                        if not all(cells.get((x, y, z)) == block
                                   for x in spans[0] for y in spans[1] for z in spans[2]):
                            break
                        (lo if direction < 0 else hi)[axis] = edge
            found.add((*lo, *hi, block))
    return sorted(found)


def cover(cells: dict, grid: int, limit: int = 60) -> list[dict]:
    """Choose up to 60 cuboids with the most yet-uncovered source voxels."""
    choices = boxes(cells, grid)
    members = [
        {(x, y, z) for x in range(b[0], b[3] + 1)
         for y in range(b[1], b[4] + 1) for z in range(b[2], b[5] + 1)}
        for b in choices
    ]
    uncovered = set(cells)
    commands = []
    while uncovered and len(commands) < limit:
        index = max(range(len(choices)), key=lambda i: len(members[i] & uncovered))
        if not (members[index] & uncovered):
            break
        box = choices[index]
        commands.append({"box": list(box[:6]), "block": box[6]})
        uncovered.difference_update(members[index])
    return commands


def convert(source: tuple) -> tuple[dict | None, str]:
    repo, revision, _, path_in_repo, _, line = source
    raw = json.loads(line)
    prompt = raw["prompt"]
    if find_held_out(prompt["text"]):
        return None, "held_out"
    target = {tuple(cell[:3]): cell[3] for cell in raw["cells"]}
    if not target:
        return None, "empty"
    item = {"version": "item.v1", "grid": raw["grid"],
            "commands": cover(target, raw["grid"])}
    issues, voxels = check_item_voxels(item, prompt.get("airborne"), raw["grid"])
    if has_errors(issues) or voxels is None:
        return None, "checker"
    actual = voxels.cells
    common = set(actual) & set(target)
    shape_iou = len(common) / len(set(actual) | set(target))
    colour_match = sum(actual[cell] == target[cell] for cell in common) / len(common) if common else 0
    if shape_iou < 0.90 or colour_match < 0.80:
        return None, "overlap_or_colour"
    short_prompt = {key: prompt[key] for key in
                    ("id", "text", "grid", "airborne", "shape", "symmetric", "colour_family", "source")
                    if key in prompt}
    row = {"id": raw["id"], "source_row_id": raw["id"],
           "source_repo": repo, "source_revision": revision, "source_path": path_in_repo,
           "prompt": short_prompt, "grid": raw["grid"], "item": item,
           "teacher": raw["teacher"], "shape_iou": round(shape_iou, 6),
           "colour_match": round(colour_match, 6), "judge_score": None}
    if scan(row):
        return None, "held_out"
    return row, "candidate"


def source_lines():
    for repo, revision, local, path_in_repo, digest in SOURCES:
        if not local.is_file() or hashlib.sha256(local.read_bytes()).hexdigest() != digest:
            raise ValueError(f"TRELLIS source missing or changed: {local}")
        with local.open() as source:
            for line in source:
                if line.strip():
                    yield repo, revision, str(local), path_in_repo, digest, line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    temporary = args.out / "candidates.jsonl.tmp"
    with ProcessPoolExecutor(max_workers=args.workers) as pool, temporary.open("w") as output:
        for row, reason in pool.map(convert, source_lines(), chunksize=1):
            counts[reason] += 1
            if row:
                output.write(json.dumps(row, separators=(",", ":")) + "\n")
            if sum(counts.values()) % 100 == 0:
                print(f"{sum(counts.values())} read, {counts['candidate']} candidates", flush=True)
    temporary.replace(args.out / "candidates.jsonl")
    (args.out / "report.json").write_text(json.dumps(dict(counts), indent=2) + "\n")
    print(dict(counts))


if __name__ == "__main__":
    main()
