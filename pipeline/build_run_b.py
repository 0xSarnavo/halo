"""Append the pinned short TRELLIS cohort to the Run A SFT export."""

import argparse
import hashlib
import json
from pathlib import Path

from worlds.data.build_files import checked, lay_out, messages

from pipeline.trellis_finalize import read_jsonl

TRELLIS_BLOB = "8cc104634554d504671f30a1bbed96c36ff5d536"
TRELLIS_DATASET_REVISION = "8faa5c4804c16e708a7a7a35ba19706a331664b1"


def build(run_a: Path, trellis: Path, out: Path) -> None:
    """Preserve both Run A splits and append the approved cohort to training."""
    snapshot = trellis.read_bytes()
    blob_hash = hashlib.sha1(f"blob {len(snapshot)}\0".encode() + snapshot).hexdigest()
    if blob_hash != TRELLIS_BLOB:
        raise ValueError("Use the approved run-b-qualifying.jsonl from the pinned TRELLIS revision")
    train = run_a / "sft-train.jsonl"
    test = run_a / "sft-test.jsonl"
    base = read_jsonl(train)
    if len(base) != 1503 or any(row["reasoning_effort"] != "none" for row in base):
        raise ValueError("Expected the 1,503 Run A training rows at reasoning effort none")
    additions = []
    for line in snapshot.splitlines():
        row = json.loads(line)
        request = {"prompt_text": row["prompt"]["text"], "grid": row["grid"]}
        reply = {"role": "assistant", "reasoning_content": "", "content": lay_out(row["item"])}
        additions.append(checked({
            "row_id": f"trellis-short:{row['source_row_id']}",
            "teacher_provider": row["teacher"]["provider"],
            "teacher_model": row["teacher"]["model"],
            "teacher_route": None,
            "prompt_style": "trellis-short",
            "noun": row["prompt"].get("noun"),
            "judge_score": row["judge_score"],
            "prompt": [*messages(request, assistant_only_reasoning=True), reply],
            "reasoning_effort": "none",
        }))
    counts = {"run_a_rows": len(base), "trellis_rows": len(additions), "train_rows": len(base) + len(additions)}
    if len(additions) != 78 or len({row["row_id"] for row in base + additions}) != counts["train_rows"]:
        raise ValueError("Expected 78 distinct TRELLIS additions with no duplicate row IDs")
    out.mkdir(parents=True, exist_ok=False)
    (out / train.name).write_bytes(train.read_bytes().rstrip(b"\n") + b"\n")
    with (out / train.name).open("a") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in additions)
    (out / test.name).write_bytes(test.read_bytes())
    report = {**counts, "trellis_revision": TRELLIS_DATASET_REVISION, "trellis_blob": TRELLIS_BLOB}
    (out / "build-report.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-a", type=Path, required=True)
    parser.add_argument("--trellis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.run_a, args.trellis, args.out)


if __name__ == "__main__":
    main()
