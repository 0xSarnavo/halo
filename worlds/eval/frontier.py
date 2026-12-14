"""Benchmark a frontier model through a subscription: plans only, scored next to ours, never used for training.

Asks for the plan alone (no notes or reasoning are requested or kept), repairs with the checker like the
teacher script, and writes `comparison_only: true` into every meta file. Calls go through the guarded
subscription wrapper (`worlds.gen.subs`), so the daily caps apply.

    python -m worlds.eval.frontier --prompts prompts.json --out runs/x/claude --tool claude --model opus --guide
"""

import argparse
import json
import sys
from pathlib import Path

from worlds.format.guide import build_format_guide
from worlds.format.schema import check_plan, format_issues, has_errors, parse_plan
from worlds.gen.design import build_design_guide
from worlds.gen.subs import SubscriptionRefused, run_claude, run_codex


def _ask(tool: str, model: str | None, text: str):
    return run_claude(text, model=model or "opus") if tool == "claude" else run_codex(text, model=model)


def benchmark(prompt: dict, tool: str, model: str | None, with_guide: bool, repairs: int) -> dict:
    """One prompt: the plan (or None), rounds and tokens; the request names it a benchmark and asks for JSON only."""
    context = build_format_guide("sizes") + ("\n\n" + build_design_guide(prompt["world_type"]) if with_guide else "")
    request = (
        "This is a benchmark of 3D scene layout. Using the format below, reply with only the JSON plan for the "
        f"prompt, nothing else.\n\n{context}\n\nPrompt: {prompt['text']}"
    )
    tokens_in = tokens_out = 0
    for round_no in range(1, repairs + 2):
        result = _ask(tool, model, request)
        tokens_in, tokens_out = tokens_in + result.input_tokens, tokens_out + result.output_tokens
        plan, issues = parse_plan(result.text)
        issues = issues or check_plan(plan)
        if not has_errors(issues):
            return {"plan": plan, "rounds": round_no, "input_tokens": tokens_in, "output_tokens": tokens_out}
        request += f"\n\nYour last plan had these problems:\n{format_issues(issues)}\nReply with the whole fixed JSON plan only."
    return {"plan": None, "rounds": repairs + 1, "input_tokens": tokens_in, "output_tokens": tokens_out}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a frontier model on world plans (comparison only).")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tool", choices=("claude", "codex"), default="claude")
    parser.add_argument("--model")
    parser.add_argument("--guide", action="store_true")
    parser.add_argument("--repairs", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for prompt in json.loads(args.prompts.read_text()):
        stem = args.out / prompt["id"]
        if stem.with_suffix(".meta.json").exists():
            continue
        try:
            result = benchmark(prompt, args.tool, args.model, args.guide, args.repairs)
        except SubscriptionRefused as err:
            sys.stdout.write(f"{prompt['id']}: STOPPED {err}\n")
            break
        if result["plan"] is not None:
            stem.with_suffix(".json").write_text(json.dumps(result["plan"], indent=1))
        meta = {"id": prompt["id"], "tool": args.tool, "model": args.model or "default", "guide": args.guide,
                "comparison_only": True, "passed": result["plan"] is not None, "rounds": result["rounds"],
                "input_tokens": result["input_tokens"], "output_tokens": result["output_tokens"]}  # fmt: skip
        stem.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
        sys.stdout.write(f"{prompt['id']}: {'pass' if result['plan'] else 'FAIL'} in {result['rounds']} round(s)\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
