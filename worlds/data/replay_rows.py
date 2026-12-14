"""Make Mini-authored general replay rows from UltraChat first user turns.

    python -m worlds.data.replay_rows --n 300 --seed 7 --env-file .env --out replay.jsonl
"""

import argparse
import json
from pathlib import Path

from worlds.data.blocklist import find_held_out, scan

MODEL = "thinkingmachines/Inkling-2-Mini"


def build_replay(index: int, text: str, answer: str, thinking: str) -> dict | None:
    """Keep a nonempty, clean Mini answer in Halo's conversation shape."""
    if not answer.strip() or not thinking.strip() or len(answer + thinking) / 2.5 > 6500:
        return None
    row = {"row_id": f"replay:ultrachat:{index}", "teacher_model": MODEL, "teacher_route": "modal",
           "prompt_style": "replay", "noun": None, "judge_score": None,
           "prompt": [{"role": "user", "content": text, "reasoning_content": None},
                      {"role": "assistant", "content": answer, "reasoning_content": thinking}]}
    return None if scan(row) else row


def main() -> None:
    """Stream seeded UltraChat turns and resume the local file by row index."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from datasets import load_dataset
    from worlds.gen.teach import chat_reply, read_env_file

    read_env_file(args.env_file)
    done = {int(row["row_id"].rsplit(":", 1)[-1]) for line in args.out.read_text().splitlines()
            if line.strip() for row in [json.loads(line)]} if args.out.exists() else set()
    dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    dataset = dataset.shuffle(seed=args.seed, buffer_size=10000)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    saved = len(done)
    with args.out.open("a") as output:
        for index, source in enumerate(dataset):
            if saved >= args.n:
                break
            if index in done:
                continue
            first = next((m.get("content", "") for m in source.get("messages", []) if m.get("role") == "user"), "")
            if not first or len(first) > 1500 or find_held_out(first):
                continue
            reply = chat_reply("modal-inkling", MODEL, [{"role": "user", "content": first}], max_tokens=8000)
            row = build_replay(index, first, reply[0], reply[3])
            if row is None:
                continue
            output.write(json.dumps(row) + "\n")
            output.flush()
            saved += 1
    print(saved, "replay rows")


if __name__ == "__main__":
    main()
