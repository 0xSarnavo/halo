"""Rebuild the 1,503 Run A training rows from the saved master table and the probe verdicts.

    python -m pipeline.legacy_blocks.build_run_a --runs <data folder> --out <folder>

Needs numpy, tokenizers and huggingface_hub. Writes selected.jsonl and Halo's sft-train.jsonl and sft-test.jsonl.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from worlds.data.build_files import lay_out, messages
from worlds.data.build_master import PROBE_VERDICT_ALIASES, judge_scores
from worlds.data.select_rows import read_jsonl, select

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
BASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
RUN_A_ROWS = 1503


def join_probe_scores(rows: list[dict], verdicts: Path) -> None:
    """Give each probe row without a score the one its judge recorded."""
    paths = [path for path in verdicts.glob("*.jsonl") if not path.name.startswith(".")]
    scores = judge_scores(paths, aliases=PROBE_VERDICT_ALIASES)
    for row in rows:
        if row["set"] == "probe" and row.get("judge_score") is None:
            key = tuple(row["row_id"].split(":")[1:3])
            if key in scores:
                row["judge_score"], row["judge_model"] = scores[key]


def count_tokens(rows: list[dict]) -> None:
    """Fill the token fields the selection caps read, for rows that could still be kept."""
    path = hf_hub_download(BASE_MODEL, "tokenizer.json", revision=BASE_REVISION)
    tokenizer = Tokenizer.from_file(path)

    def count(text: str | None) -> int:
        return len(tokenizer.encode(text or "", add_special_tokens=False).ids)

    for row in rows:
        if row.get("valid") is True and not row.get("comparison_only") and (row.get("judge_score") or 0) >= 4:
            row["tok_prompt"] = sum(count(turn["content"]) for turn in messages(row))
            row["tok_thinking"] = count(row.get("maker_thinking"))
            row["tok_answer"] = count(lay_out(row["item"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.runs / "training-data-plan/data/master.jsonl")
    join_probe_scores(rows, args.runs / "item-probe/judge")
    count_tokens(rows)
    kept = [row for row in select(rows, short_csv_only=True)[0] if row["split"] == "train"]
    if len(kept) != RUN_A_ROWS:
        raise ValueError(f"Expected {RUN_A_ROWS} rows, got {len(kept)}")
    args.out.mkdir(parents=True, exist_ok=True)
    selected = args.out / "selected.jsonl"
    selected.write_text("".join(json.dumps(row) + "\n" for row in kept))
    subprocess.run([
        sys.executable, "-m", "worlds.data.build_files", "sft", "--selected", str(selected), "--style", "P",
        "--assistant-only-reasoning", "--reasoning-effort", "none", "--out", str(args.out),
    ], check=True)  # fmt: skip


if __name__ == "__main__":
    main()
