"""The one-command offline eval: fresh seeded prompts, a model writes plans, our grader scores them.

Generation runs with transformers in one process (no server, no API key); grading is pure Python (format gates,
solver, world checks). Writes `items.jsonl` (every output and score) and `summary.json`, and prints a table.

    python -m worlds.eval.run_eval --model thinkingmachines/Inkling-2-Mini --seed 0 --gen_seed 0 --out /tmp/eval
    python -m worlds.eval.run_eval --grade-dir runs/x/plans --prompts prompts.json --out /tmp/eval   # grade only
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from worlds.eval.generate import bootstrap_ci, generate_transformers
from worlds.format.guide import build_format_guide
from worlds.format.schema import check_plan, has_errors, parse_plan
from worlds.gen.prompts import generate_prompts
from worlds.grader.world_checks import run_world_checks
from worlds.solver.solve import solve

SYSTEM_PROMPT = "You design small 3D worlds and write them as one JSON plan in this format.\n\n"


def build_messages(prompt_text: str) -> list[dict]:
    """The chat for one prompt: the format and library as system text, the prompt as the user turn."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT + build_format_guide("ids")},
        {"role": "user", "content": f"Prompt: {prompt_text}\n\nWrite the plan as one JSON object."},
    ]


def grade(text: str, prompt: dict) -> dict:
    """Scores one model output: valid or not, each world check, and the composite (0 when the plan is invalid)."""
    plan, issues = parse_plan(text)
    issues = issues or check_plan(plan)
    row = {"valid": not has_errors(issues), "issues": sorted({i.code for i in issues if i.severity == "error"})}
    if not row["valid"]:
        return {**row, "checks": {}, "composite": 0.0}
    checks = run_world_checks(plan, solve(plan), prompt["things"])
    scores = {c.name: round(c.score, 3) for c in checks}
    return {**row, "checks": scores, "composite": round(statistics.fmean(scores.values()), 4)}


def summarise(items: list[dict], seed: int) -> dict:
    """Valid rate, composite mean with its interval, tokens, and the same per world type."""

    def block(rows: list[dict]) -> dict:
        composite = [r["composite"] for r in rows]
        low, high = bootstrap_ci(composite, seed)
        return {
            "n": len(rows),
            "valid_rate": round(sum(r["valid"] for r in rows) / max(1, len(rows)), 4),
            "composite": round(statistics.fmean(composite), 4) if rows else 0.0,
            "composite_ci95": [round(low, 4), round(high, 4)],
            "output_tokens_mean": round(statistics.fmean(r["output_tokens"] for r in rows), 1) if rows else 0.0,
        }

    by_type: dict[str, list[dict]] = {}
    for row in items:
        by_type.setdefault(row["world_type"], []).append(row)
    return {"all": block(items), "by_world_type": {k: block(v) for k, v in sorted(by_type.items())}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline world-plan eval: generate and grade.")
    parser.add_argument("--model", help="hub id or local path (omit with --grade-dir)")
    parser.add_argument("--adapter", help="a LoRA adapter to load on top of --model")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed")
    parser.add_argument("--gen_seed", type=int, default=0, help="prompt generator seed (new seed = fresh prompts)")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--split", choices=("held_out", "train"), default="held_out")
    parser.add_argument("--max_new_tokens", type=int, default=12000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--grade-dir", type=Path, help="grade saved plans <id>.json (with <id>.meta.json tokens)")
    parser.add_argument("--prompts", type=Path, help="prompts file for --grade-dir")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if args.grade_dir:
        prompts = json.loads(args.prompts.read_text())
        texts = []
        for p in prompts:
            plan_file, meta_file = args.grade_dir / f"{p['id']}.json", args.grade_dir / f"{p['id']}.meta.json"
            meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
            texts.append((plan_file.read_text() if plan_file.exists() else "", meta.get("output_tokens", 0)))
    else:
        from dataclasses import asdict  # noqa: PLC0415

        prompts = [asdict(p) for p in generate_prompts(args.gen_seed, args.n, args.split)]
        chats = [build_messages(p["text"]) for p in prompts]
        texts = generate_transformers(args.model, args.adapter, chats, args.max_new_tokens, args.batch_size,
                                      args.temperature, args.seed)  # fmt: skip
    items = []
    with (args.out / "items.jsonl").open("w") as f:
        for prompt, (text, tokens) in zip(prompts, texts, strict=True):
            row = {"id": prompt["id"], "world_type": prompt["world_type"], "prompt": prompt["text"],
                   "output_tokens": tokens, **grade(text, prompt), "output": text}  # fmt: skip
            items.append(row)
            f.write(json.dumps(row) + "\n")
    summary = {"model": args.model or str(args.grade_dir), "adapter": args.adapter, "seed": args.seed,
               "gen_seed": args.gen_seed, "split": args.split, "n": len(items), "seconds": round(time.time() - started),
               **summarise(items, args.seed)}  # fmt: skip
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    a = summary["all"]
    sys.stdout.write(
        f"\n{summary['model']}  n={a['n']}  valid {a['valid_rate']:.0%}  composite {a['composite']:.3f} "
        f"[{a['composite_ci95'][0]:.3f}, {a['composite_ci95'][1]:.3f}]  tokens {a['output_tokens_mean']:.0f}\n"
    )
    for world_type, b in summary["by_world_type"].items():
        sys.stdout.write(
            f"  {world_type:14s} n={b['n']:3d}  valid {b['valid_rate']:.0%}  composite {b['composite']:.3f}\n"
        )


if __name__ == "__main__":
    main()
