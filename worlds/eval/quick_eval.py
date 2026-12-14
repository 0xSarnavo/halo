"""Guard and log seed-zero scores made by the official item eval.

    python -m worlds.eval.quick_eval --gen_seed 0 --model item --max_tokens 15000 --out /tmp/quick
"""

import argparse
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from pipeline.paths import DATA
from worlds.eval import run_item_eval
from worlds.eval.generate import generate_vllm
from worlds.gen.item_prompts import generate_item_prompts
from worlds.gen.teach import read_env_file
from worlds.items.checks import grade_item


def main() -> None:
    """Call the official eval and append one seed-zero look."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gen_seed", type=int, required=True)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--split", default="held_out")
    parser.add_argument("--provider", default="modal-inkling")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max_tokens", type=int, required=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--url")
    parser.add_argument("--reasoning_effort")
    parser.add_argument("--samples", type=int)
    args = parser.parse_args()
    if args.env_file.exists():
        read_env_file(args.env_file)
    if args.url:
        os.environ["VLLM_SERVER_URL"] = args.url
    else:
        os.environ["VLLM_SERVER_URL"] = os.environ.get("MODAL_INKLING_URL", os.environ.get("VLLM_SERVER_URL", ""))
    if os.environ.get("MODAL_INKLING_KEY"):
        os.environ["VLLM_API_KEY"] = os.environ["MODAL_INKLING_KEY"]
    frozen = DATA / "training-data-plan/data/frozen.json"
    if args.gen_seed in (1, 2, 3) and args.model != "thinkingmachines/Inkling-2-Mini" and not frozen.exists():
        parser.error("report seeds 1-3 are closed to trained models until frozen.json exists")
    official = ["--engine", "vllm", "--model", args.model, "--n", str(args.n), "--split", args.split,
                "--gen_seed", str(args.gen_seed), "--seed", str(args.gen_seed), "--max_new_tokens", str(args.max_tokens),
                "--temperature", str(args.temperature), "--concurrency", str(args.workers), "--visual", "none", "--out", str(args.out)]
    if args.reasoning_effort:
        official += ["--reasoning_effort", args.reasoning_effort]
    original_argv = sys.argv
    try:
        sys.argv = ["run_item_eval", *official]
        run_item_eval.main()
    finally:
        sys.argv = original_argv
    if args.gen_seed == 0:
        summary = json.loads((args.out / "summary.json").read_text())
        log = DATA / "training-data-plan/data/seed0-looks.md"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as file:
            file.write(f"{datetime.now(timezone.utc).isoformat()} | {args.model} | {summary['all']['valid_rate']} | {summary['all']['composite']}\n")
    if args.samples:
        prompts = [asdict(p) for p in generate_item_prompts(args.gen_seed, args.n, args.split)]
        rows = []
        for sample in range(args.samples):
            chats = [run_item_eval.build_item_messages(p["text"], p["grid"]) for p in prompts]
            outputs, _ = generate_vllm(os.environ["VLLM_SERVER_URL"], args.model, chats, args.max_tokens,
                                       args.temperature, args.gen_seed + sample * 10000, args.workers, args.reasoning_effort)
            for prompt, (output, tokens) in zip(prompts, outputs, strict=True):
                rows.append({**prompt, "sample": sample, "output": output, "output_tokens": tokens,
                             "grade": grade_item(output, prompt)})
        (args.out / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
