"""Join blind judge scores onto short TRELLIS rows and select Run B additions.

    python -m pipeline.trellis_finalize --folder ../runs/trellis-short-run-b
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from worlds.data.blocklist import scan
from worlds.data.select_rows import contamination
from worlds.format.schema import has_errors
from worlds.items.format import check_item_voxels
from worlds.items.voxels import voxelize

from pipeline.trellis_short import source_lines


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))


def verify_sources(rows: list[dict]) -> None:
    """Recompute the reported overlap against the pinned original voxel files."""
    chosen = {row["source_row_id"]: row for row in rows}
    found = set()
    for repo, revision, _, path, _, line in source_lines():
        original = json.loads(line)
        row = chosen.get(original["id"])
        if row is None:
            continue
        if (row["source_repo"], row["source_revision"], row["source_path"]) != (repo, revision, path):
            raise ValueError(f"source provenance mismatch: {row['id']}")
        actual = voxelize(row["item"]).cells
        target = {tuple(cell[:3]): cell[3] for cell in original["cells"]}
        common = set(actual) & set(target)
        shape_iou = len(common) / len(set(actual) | set(target))
        colour_match = sum(actual[cell] == target[cell] for cell in common) / len(common)
        if (shape_iou < 0.90 or colour_match < 0.80
                or abs(shape_iou - row["shape_iou"]) > 1e-6
                or abs(colour_match - row["colour_match"]) > 1e-6):
            raise ValueError(f"source metrics mismatch: {row['id']}")
        found.add(row["id"])
    if found != {row["id"] for row in rows}:
        raise ValueError("selected rows missing from pinned source")


def finalize(folder: Path) -> dict:
    candidates = read_jsonl(folder / "candidates.jsonl")
    verdicts = read_jsonl(folder / "judge/judge-codex.jsonl")
    by_id = {}
    for verdict in verdicts:
        if verdict["id"] in by_id:
            raise ValueError(f"duplicate judge result: {verdict['id']}")
        by_id[verdict["id"]] = verdict
    if len({row["id"] for row in candidates}) != len(candidates):
        raise ValueError("duplicate candidate id")
    scored = []
    counts = Counter()
    for row in candidates:
        verdict = by_id.get(row["id"])
        score = ((verdict or {}).get("verdicts") or {}).get("short", {}).get("score")
        if not isinstance(score, int) or not 1 <= score <= 5:
            counts["unjudged"] += 1
            continue
        if (verdict["judge"]["model"] != "gpt-6-luna"
                or verdict["judge"]["prompt_version"] != "judge-v1"):
            raise ValueError(f"wrong judge for {row['id']}")
        row["judge_score"] = score
        row["judge_model"] = verdict["judge"]["model"]
        scored.append(row)
        counts[f"score_{score}"] += 1
    write_jsonl(folder / "scored-candidates.jsonl", scored)
    eligible = []
    for row in scored:
        item, prompt = row["item"], row["prompt"]
        issues, _ = check_item_voxels(item, prompt.get("airborne"), row["grid"])
        if (row["judge_score"] < 4 or len(item["commands"]) > 60
                or row["shape_iou"] < 0.90 or row["colour_match"] < 0.80
                or has_errors(issues) or scan(row)):
            continue
        eligible.append(row)
    eligible.sort(key=lambda row: (-row["judge_score"], -row["shape_iou"], row["id"]))
    chosen = eligible[:375]
    verify_sources(chosen)
    for row in chosen:
        row["comparison_only"] = False  # the Dec 13 Run B exception in competition/DECISIONS.md
    audit = contamination([
        {"prompt_text": row["prompt"]["text"], "noun": row["prompt"].get("noun"), "split": "train"}
        for row in chosen
    ], "0-9", 300)
    if audit["exact_text_matches"] or audit["held_out_hits_in_train"]:
        raise ValueError(f"held-out contamination: {audit}")
    write_jsonl(folder / "run-b-qualifying.jsonl", chosen)
    report = {"candidates": len(candidates), "scored": len(scored), "eligible": len(eligible),
              "selected": len(chosen), "unjudged": counts["unjudged"],
              "by_score": {k: v for k, v in counts.items() if k.startswith("score_")},
              "held_out_audit": audit}
    (folder / "final-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(finalize(args.folder), indent=2))


if __name__ == "__main__":
    main()
