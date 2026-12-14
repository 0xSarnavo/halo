"""Convert allowed public voxel JSONL rows to checked item.v1, and scan prompt sources.

    python -m worlds.data.convert_external --datasets ../runs/scrape/02-datasets/datasets.jsonl --downloads ../runs/scrape/02-datasets/downloads --out ../runs/training-data-plan/data/ext

Parquet and dynamic Three.js scenes are reported as unsupported under the stdlib/NumPy runtime.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from worlds.data.blocklist import find_held_out, scan
from worlds.items.checks import grade_item
from worlds.items.format import PALETTE, check_item_voxels
from worlds.items.voxels import find_bodies, voxelize

LICENSES = {"MIT", "Apache-2.0", "CC-BY-4.0"}
TARGETS = ("hf-ccore-ThreeJS-3D-Scenes", "hf-saidutta69-ThreeJS-3D-Scenes-Extended",
           "hf-liumindmind-Fable-Kawaii-3D-ThreeJS")


def palette_block(value: object) -> str:
    """Map an RGB or palette colour to the nearest item block."""
    if isinstance(value, str) and value in PALETTE:
        return value
    if isinstance(value, str) and re.fullmatch(r"#?[0-9a-fA-F]{6}", value):
        colour = value.lstrip("#")
        rgb = tuple(int(colour[i:i + 2], 16) for i in (0, 2, 4))
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        rgb = tuple(int(x) for x in value)
    else:
        raise ValueError(f"unsupported voxel colour {value!r}")
    return min(PALETTE, key=lambda block: sum((rgb[i] - int(PALETTE[block][0][1 + 2*i:3 + 2*i], 16))**2 for i in range(3)))


def cells_from_row(row: dict) -> dict[tuple[int, int, int], str]:
    """Read explicit colored cells or a three-dimensional voxel array."""
    raw = row.get("cells") or row.get("voxel_grid") or row.get("voxels") or row.get("voxel")
    if isinstance(raw, dict):
        raw = raw.get("cells") or raw.get("array")
    if not isinstance(raw, list):
        raise ValueError("no voxel array; voxel may be a boolean scene label")
    cells = {}
    if raw and all(isinstance(cell, (list, tuple)) and len(cell) == 4 and all(isinstance(v, int) for v in cell[:3]) for cell in raw):
        for x, y, z, colour in raw:
            cells[(x, y, z)] = palette_block(colour)
    else:
        for x, plane in enumerate(raw):
            if not isinstance(plane, list):
                raise ValueError("invalid voxel array")
            for y, line in enumerate(plane):
                if not isinstance(line, list):
                    raise ValueError("invalid voxel array")
                for z, colour in enumerate(line):
                    if colour not in (None, False, 0, "", "air"):
                        cells[(x, y, z)] = palette_block(colour)
    if not cells or any(min(cell) < 0 or max(cell) >= 32 for cell in cells):
        raise ValueError("empty or out-of-grid voxels")
    return cells


def boxes_for_body(cells: dict[tuple[int, int, int], str], body: set[tuple[int, int, int]]) -> list[dict]:
    """Greedily cover every body cell with exact same-colour boxes."""
    remaining = set(body)
    commands = []
    while remaining:
        x0, y0, z0 = min(remaining, key=lambda c: (c[1], c[2], c[0]))
        block = cells[(x0, y0, z0)]
        x1 = x0
        while (x1 + 1, y0, z0) in remaining and cells[(x1 + 1, y0, z0)] == block:
            x1 += 1
        z1 = z0
        while all((x, y0, z1 + 1) in remaining and cells[(x, y0, z1 + 1)] == block for x in range(x0, x1 + 1)):
            z1 += 1
        y1 = y0
        while all((x, y1 + 1, z) in remaining and cells[(x, y1 + 1, z)] == block
                  for x in range(x0, x1 + 1) for z in range(z0, z1 + 1)):
            y1 += 1
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                for z in range(z0, z1 + 1):
                    remaining.remove((x, y, z))
        commands.append({"part": "body", "box": [x0, y0, z0, x1, y1, z1], "block": block})
        if len(commands) > 120:
            raise ValueError("more than 120 shape commands")
    return commands


def convert_voxels(row: dict) -> list[tuple[dict, dict]]:
    """Make one item per connected body and require exact source cell positions and mapped colours."""
    cells = cells_from_row(row)
    grid = next((g for g in (16, 24, 32) if max(max(cell) for cell in cells) < g), 32)
    results = []
    for body in find_bodies(cells):
        item = {"version": "item.v1", "grid": grid, "commands": boxes_for_body(cells, body)}
        actual = voxelize(item).cells
        target = {cell: cells[cell] for cell in body}
        if actual != target:
            raise ValueError("re-voxelized cells differ from the source (tolerance 0)")
        results.append((item, {"grid": grid, "airborne": not any(cell[1] == 0 for cell in body)}))
    return results


def prompt_of(row: dict) -> str:
    """Use the source prompt or the first user turn, never a model reply."""
    if isinstance(row.get("prompt"), str):
        return row["prompt"]
    if isinstance(row.get("prompt_text"), str):
        return row["prompt_text"]
    for message in row.get("messages") or []:
        if message.get("role") == "user":
            return message.get("content") or ""
    return row.get("title") or row.get("name") or ""


def read_rows(folder: Path):
    """Yield actual JSONL rows and preview rows for a downloaded source."""
    paths = [path for path in sorted(folder.rglob("*.jsonl")) if path.name != "heldout.jsonl"]
    if any(path.name != "samples.jsonl" for path in paths):
        paths = [path for path in paths if path.name != "samples.jsonl"]
    for path in paths:
        for line in path.read_text().splitlines():
            if line.strip():
                raw = json.loads(line)
                yield path, raw.get("row_preview", raw)


def has_scene_html(row: dict) -> bool:
    """Recognize a Three.js HTML scene whose geometry is not a voxel array."""
    for message in row.get("messages") or []:
        if message.get("role") == "assistant":
            content = message.get("content") or ""
            if "<html" in content.lower() or "THREE." in content:
                return True
    return False


def convert_dataset(meta: dict, folder: Path) -> tuple[list[dict], Counter]:
    """Convert explicit voxel arrays and report unsupported scene HTML honestly."""
    if meta.get("license") not in LICENSES:
        raise ValueError(f"unapproved license for {meta.get('id')}: {meta.get('license')}")
    if meta.get("verdict") != "allowed":
        return [], Counter({"not_allowed": 1})
    results, counts = [], Counter()
    if not folder.exists():
        return [], Counter({"not_downloaded": 1})
    for path, row in read_rows(folder):
        if len(results) >= 5000:
            counts["dataset_cap"] += 1
            break
        text = prompt_of(row)
        if not text:
            counts["no_prompt"] += 1
            continue
        if find_held_out(text):
            counts["held_out_prompt"] += 1
            continue
        try:
            converted = convert_voxels(row)
        except ValueError as err:
            category = ("unsupported_html_rows" if has_scene_html(row) else "unsupported_voxel_rows") if "voxel array" in str(err) else "conversion_error"
            counts[category] += 1
            continue
        if scan(row):
            counts["held_out_row"] += 1
            continue
        model = row.get("teacher_model") or meta.get("text_model")
        if not isinstance(model, str) or not model or model.lower().startswith(("unknown", "stated:")) or "," in model or ";" in model:
            counts["unknown_exact_teacher"] += 1
            continue
        model = model.split(" (")[0]
        for index, (item, prompt) in enumerate(converted):
            prompt["text"] = text
            grade = grade_item(item, prompt)
            if not grade["gate"] or check_item_voxels(item, prompt["airborne"], prompt["grid"])[1] is None:
                counts["failed_gate"] += 1
                continue
            source_id = row.get("id") if row.get("id") is not None else row.get("uid")
            if source_id is None:
                source_id = counts["seen"]
            results.append({"id": f"{meta['id']}:{source_id}:{index}", "set": "ext",
                            "source": meta["id"], "license": meta["license"], "teacher_model": model,
                            "teacher_provider": "public-dataset", "prompt_credit": f"public dataset {meta['id']}",
                            "prompt_text": text, "grid": prompt["grid"],
                            "airborne": prompt["airborne"], "item": item, "judge_score": None, "structure": None,
                            "tok_prompt": None, "tok_thinking": None, "tok_answer": None,
                            "comparison_only": False})
            counts["converted"] += 1
        counts["seen"] += 1
    if list(folder.rglob("*.parquet")):
        counts["unsupported_parquet_files"] = len(list(folder.rglob("*.parquet")))
    return results, counts


def scan_prompt_sources(datasets: Path, downloads: Path, out: Path) -> Counter:
    """Emit only clean prompt-source texts, never source training rows."""
    counts = Counter()
    paths = [(downloads / "hf-FreedomIntelligence-BlendNet/BlendNet.jsonl", "instruction"),
             (datasets.parent.parent / "03-real-prompts/prompts-raw.jsonl", "text")]
    with out.open("w") as output:
        for path, field in paths:
            if not path.exists():
                counts["prompt_source_missing"] += 1
                continue
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                source = json.loads(line)
                text = source.get(field)
                if not isinstance(text, str) or not text.strip():
                    continue
                if find_held_out(text):
                    counts["prompt_held_out_dropped"] += 1
                    continue
                output.write(json.dumps({"id": source.get("id"), "text": text, "source": source.get("dataset") or path.parent.name}) + "\n")
                counts["prompts_emitted"] += 1
    return counts


def main() -> None:
    """Convert allowed source files, then write rows and a report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--downloads", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    rows, report = [], {}
    for line in args.datasets.read_text().splitlines():
        if not line.strip():
            continue
        meta = json.loads(line)
        identifier = meta.get("id", "")
        if (only is not None and identifier not in only) or not any(identifier.startswith(prefix) for prefix in TARGETS):
            continue
        if meta.get("verdict") != "allowed":
            continue
        converted, counts = convert_dataset(meta, args.downloads / identifier)
        rows.extend(converted[:5000])
        report[identifier] = dict(counts)
    (args.out / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    report["prompt_sources"] = dict(scan_prompt_sources(args.datasets, args.downloads, args.out / "prompts.jsonl"))
    report["rows"] = len(rows)
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
