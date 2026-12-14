"""Rebuild the Dec 9 blocks-only SFT dataset for historical verification.

The dataset includes TRELLIS rows. New training with them requires the team lead's approval.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer
from worlds.data.blocklist import scan
from worlds.data.build_files import lay_out, messages, write_files
from worlds.data.convert_external import boxes_for_body, cells_from_row
from worlds.items.format import check_item_voxels, has_errors
from worlds.items.voxels import voxelize

PROBE_REVISION = "ec82261b91fee7015eeeea17284289cf7655bc08"
SOURCES = (
    ("opus", "halo-opus-ec82261-rows.jsonl", "halo-private/item-probe", PROBE_REVISION,
     "comparison-opus/rows.jsonl", 2377701, 300, "claude-opus-5-5",
     "86f0edd9aff8b260a4aa2c9ec05402a88810d43f4f182a54f29ea953651f97e6"),
    ("trellis-probe", "halo-trellis-probe-ec82261-rows.jsonl", "halo-private/item-probe", PROBE_REVISION,
     "gen3d-blip3d/rows.jsonl", 13199512, 300, "microsoft/TRELLIS-text-xlarge",
     "403668026e0c14fe8c3bc82dd85bcc7e02f9e4571cdac12fb328036342d2b26d"),
    ("trellis-csv", "rows.jsonl", "halo-private/item-trellis-csv", "de226c161042d60e04741c88ef310769c58c3ed1",
     "rows.jsonl", 139464772, 2000, "microsoft/TRELLIS-text-xlarge",
     "457c4e2e73b3d13ce7b94a061a9b570ab7e55987d2a72bf47409010d60cc750a"),
)


def rebuild_data(source_dir: Path, out: Path) -> None:
    """Recreate the historical token-filtered rows from the pinned sources."""
    tokenizer = AutoTokenizer.from_pretrained(
        "thinkingmachines/Inkling-2-Mini", revision="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", local_files_only=True,
    )
    counts = {}
    records = []
    seen = set()
    for label, name, repo, revision, repo_path, size, count, model, sha256 in SOURCES:
        path = source_dir / name
        if path.stat().st_size != size:
            raise ValueError(f"source file size mismatch: {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != sha256:
            raise ValueError(f"source SHA-256 mismatch: {path}")
        stats = Counter()
        ids = set()
        with path.open() as stream:
            for line in stream:
                record = json.loads(line)
                prompt = record["prompt"]
                identifier = record["id"]
                if identifier in ids or record["teacher"]["model"] != model or prompt["id"] != identifier:
                    raise ValueError(f"invalid source provenance or duplicate ID: {label}/{identifier}")
                ids.add(identifier)
                stats["source_rows"] += 1
                text = prompt["text"]
                grid = prompt["grid"]
                if scan(text):
                    stats["held_out_prompt"] += 1
                    continue
                if label == "opus":
                    item = record["item"]
                    parts = (record.get("notes") or "").strip().split("\n", 1)[0]
                    parts = parts if parts.startswith("Parts: ") else ""
                else:
                    source_cells = cells_from_row(record)
                    try:
                        commands = boxes_for_body(source_cells, set(source_cells))
                    except ValueError as error:
                        if "more than 120" not in str(error):
                            raise
                        stats["over_command_cap"] += 1
                        continue
                    item = {"version": "item.v1", "grid": grid, "commands": commands}
                    parts = "Parts: " + ", ".join(dict.fromkeys(command["part"] for command in commands))
                    if voxelize(item).cells != source_cells:
                        raise ValueError(f"voxels changed in conversion: {label}/{identifier}")
                if not item:
                    stats["empty"] += 1
                    continue
                if scan(item) or scan(parts):
                    stats["held_out_item_or_parts"] += 1
                    continue
                issues, voxels = check_item_voxels(item, prompt.get("airborne"), grid)
                if has_errors(issues):
                    stats["checker:" + next(issue.code for issue in issues if issue.severity == "error")] += 1
                    continue
                answer = lay_out(item)
                signature = (text.strip().casefold(), grid, frozenset(voxels.cells.items()))
                if signature in seen:
                    stats["exact_duplicate"] += 1
                    continue
                turns = [*messages({"prompt_text": text, "grid": grid}),
                         {"role": "assistant", "reasoning_content": parts, "content": answer}]
                answer_tokens = len(tokenizer.encode(answer, add_special_tokens=False))
                full = tokenizer.apply_chat_template(turns, tokenize=False)
                full_tokens = len(tokenizer.encode(full, add_special_tokens=False))
                if answer_tokens > 2500 or full_tokens > 6500:
                    stats["over_token_cap"] += 1
                    continue
                seen.add(signature)
                stats["kept"] += 1
                stats["full_tokens"] += full_tokens
                records.append({"row_id": f"{label}:{identifier}", "teacher_model": model,
                                "source_repo": repo, "source_revision": revision,
                                "source_file": repo_path, "prompt": turns})
        if len(ids) != count:
            raise ValueError(f"source row count mismatch: {path}")
        counts[label] = {"repo": repo, "revision": revision, "path": repo_path, "sha256": digest, **stats}
        print(label, stats, flush=True)

    if {row["teacher_model"] for row in records} != {src[-2] for src in SOURCES}:
        raise ValueError(f"need accepted rows from both source models: {counts}")
    write_files("sft", records, out, 100, {
        "sources": counts,
        "render": "blocks",
        "test_is_training_sample": True,
        "total_chat_tokens": sum(source_counts["full_tokens"] for source_counts in counts.values()),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rebuild_data(args.source_dir, args.out)


if __name__ == "__main__":
    main()
