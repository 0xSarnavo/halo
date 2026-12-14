"""Generate and grade fresh seeded item prompts with the official vLLM path.

Launch one H100 with image public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133:
    vllm serve thinkingmachines/Inkling-2-Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 --served-model-name thinkingmachines/Inkling-2-Mini --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 --max-model-len 49152 --gpu-memory-utilization 0.82 --reasoning-parser inkling --enable-prefix-caching --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' --enable-lora --max-lora-rank 16 --lora-target-modules qkvr wo_ud --lora-modules item=<exported-adapter-folder>
Export a saved adapter with `halo run export-engine-adapter --adapter_dir <checkpoint> --output_dir <folder>`;
fetch a released folder with `modal volume get halo-runs <volume-adapter-path> <local-adapter-folder>`
and mount it on the server before launch. The base server omits the LoRA flags.

    VLLM_SERVER_URL=<url> python -m worlds.eval.run_item_eval --engine vllm --model item --seed 1 --gen_seed 1 --n 300 --split held_out --max_new_tokens 15000 --temperature 0.7 --concurrency 48 --visual none --out /tmp/items
    python -m worlds.eval.run_item_eval --engine transformers --model <local-model> --adapter <optional-adapter> --batch_size 32 --out /tmp/items
    python -m worlds.eval.run_item_eval --grade-dir /tmp/items --out /tmp/regraded

--seed controls sampling; --gen_seed controls prompts; --n is prompt count; --split selects nouns;
--max_new_tokens is the answer cap; --temperature controls sampling; --concurrency limits open
server requests; --batch_size applies to transformers only; --visual none uses structure grading;
--server_url overrides VLLM_SERVER_URL; --reasoning_effort optionally sets model thinking;
--out writes items.jsonl and summary.json outside the repo.
"""

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, fields
from pathlib import Path

from worlds.eval.generate import bootstrap_ci, generate_transformers, generate_vllm
from worlds.gen.item_prompts import SPLITS, ItemPrompt, generate_item_prompts
from worlds.items.checks import SCORE_NAMES, grade_item, resolve_failure
from worlds.items.format import parse_item
from worlds.items.guide import build_item_guide, build_item_request

VISUAL_MODES = ("none",)


def build_item_messages(prompt_text: str, grid: int) -> list[dict]:
    """The chat for one prompt: the item format guide as system text, the prompt and its grid as the user turn."""
    return [
        {"role": "system", "content": build_item_guide()},
        {"role": "user", "content": build_item_request(prompt_text, grid)},
    ]


def resolve_composite(grade: dict) -> float:
    """The row's headline score: the full composite when a visual score exists, else the structure-only one."""
    composite = grade.get("composite")
    return float(composite if composite is not None else grade.get("composite_structure") or 0.0)


def resolve_structure_scores(grade: dict) -> dict[str, float]:
    """The structure scores that applied to a row that passed the gate (None: the prompt gave nothing to measure).

    A failed gate gives none, so score means describe valid items and the composite carries the failures.
    """
    if not grade.get("gate"):
        return {}
    return {name: float(score) for name, score in grade["scores"].items() if score is not None}


def count_commands(text: str) -> int:
    """How many commands the output's item holds (0 when no item parses)."""
    item, _ = parse_item(text)
    commands = item.get("commands") if isinstance(item, dict) else None
    return len(commands) if isinstance(commands, list) else 0


def summarise(rows: list[dict], seed: int) -> dict:
    """Valid rate, composite mean with its 95% interval, each structure score and commands over valid items, tokens,
    and failed rows counted by checker code (what training must fix): all, by category and by split."""

    def block(group: list[dict]) -> dict:
        composite = [resolve_composite(r["grade"]) for r in group]
        low, high = bootstrap_ci(composite, seed)
        per_score = [resolve_structure_scores(r["grade"]) for r in group]
        valid = [r for r in group if r["grade"]["gate"]]
        return {
            "n": len(group),
            "valid_rate": round(len(valid) / max(1, len(group)), 4),
            "composite": round(statistics.fmean(composite), 4) if group else 0.0,
            "composite_ci95": [round(low, 4), round(high, 4)],
            "scores": {
                name: round(statistics.fmean(values), 4)
                for name in SCORE_NAMES
                if (values := [s[name] for s in per_score if name in s])
            },
            "output_tokens_mean": round(statistics.fmean(r["output_tokens"] for r in group), 1) if group else 0.0,
            "commands_mean": round(statistics.fmean(r["commands"] for r in valid), 1) if valid else 0.0,
            "failures": dict(Counter(r["failure"] for r in group if r.get("failure")).most_common()),
        }

    def grouped(key: str) -> dict:
        groups: dict[str, list[dict]] = {}
        for row in rows:
            groups.setdefault(row[key], []).append(row)
        return {k: block(v) for k, v in sorted(groups.items())}

    return {"all": block(rows), "by_category": grouped("category"), "by_split": grouped("split")}


def _load_saved(grade_dir: Path, prompts_file: Path | None) -> tuple[list[dict], list[tuple[str, int]]]:
    """Prompts and (text, tokens) outputs to regrade: a previous run's items.jsonl, or <id>.json files plus a
    prompts file (JSON list or JSONL)."""
    if prompts_file is None:
        rows = [json.loads(line) for line in (grade_dir / "items.jsonl").read_text().splitlines() if line]
        keys = {f.name for f in fields(ItemPrompt)}
        return [{k: v for k, v in r.items() if k in keys} for r in rows], [
            (r["output"], r["output_tokens"]) for r in rows
        ]
    raw = prompts_file.read_text()
    prompts = (
        [json.loads(line) for line in raw.splitlines() if line] if prompts_file.suffix == ".jsonl" else json.loads(raw)
    )
    outputs = []
    for p in prompts:
        item_file, meta_file = grade_dir / f"{p['id']}.json", grade_dir / f"{p['id']}.meta.json"
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        outputs.append((item_file.read_text() if item_file.exists() else "", meta.get("output_tokens", 0)))
    return prompts, outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline item eval: generate and grade.")
    parser.add_argument("--model", help="hub id or local path (omit with --grade-dir)")
    parser.add_argument("--adapter", help="a LoRA adapter to load on top of --model")
    parser.add_argument("--engine", choices=("vllm", "transformers"), default="vllm")
    parser.add_argument("--server_url", help="vLLM base URL; else VLLM_SERVER_URL")
    parser.add_argument("--concurrency", type=int, default=48)
    parser.add_argument("--reasoning_effort")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed")
    parser.add_argument("--gen_seed", type=int, default=0, help="prompt generator seed (new seed = fresh prompts)")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--split", choices=SPLITS, default="held_out")
    parser.add_argument("--max_new_tokens", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--visual", choices=VISUAL_MODES, default="none", help="visual scorer (none: structure only)")
    parser.add_argument("--grade-dir", type=Path, help="regrade saved outputs: a run's items.jsonl, or <id>.json")
    parser.add_argument("--prompts", type=Path, help="prompts file for <id>.json outputs in --grade-dir")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.grade_dir and not args.model:
        parser.error("pass --model to generate, or --grade-dir to regrade saved outputs")
    if not args.grade_dir and args.engine == "vllm" and args.adapter:
        parser.error("--adapter is for --engine transformers; the vLLM server holds the adapter")
    server_url = args.server_url or os.environ.get("VLLM_SERVER_URL")
    if not args.grade_dir and args.engine == "vllm" and not server_url:
        parser.error("--engine vllm needs --server_url or VLLM_SERVER_URL; use --engine transformers without a server")
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    request_errors = 0
    if args.grade_dir:
        prompts, outputs = _load_saved(args.grade_dir, args.prompts)
    else:
        prompts = [asdict(p) for p in generate_item_prompts(args.gen_seed, args.n, args.split)]
        chats = [build_item_messages(p["text"], p["grid"]) for p in prompts]
        if args.engine == "vllm":
            outputs, request_errors = generate_vllm(server_url, args.model, chats, args.max_new_tokens,
                                                    args.temperature, args.seed, args.concurrency,
                                                    args.reasoning_effort)
        else:
            outputs = generate_transformers(args.model, args.adapter, chats, args.max_new_tokens, args.batch_size,
                                            args.temperature, args.seed)  # fmt: skip
    rows = []
    with (args.out / "items.jsonl").open("w") as f:
        for prompt, (text, tokens) in zip(prompts, outputs, strict=True):
            grade = grade_item(text, prompt, visual=None)
            row = {**prompt, "output_tokens": tokens, "commands": count_commands(text), "grade": grade,
                   "failure": resolve_failure(grade, text), "output": text}  # fmt: skip
            rows.append(row)
            f.write(json.dumps(row) + "\n")
    summary = {"model": args.model or str(args.grade_dir), "adapter": args.adapter, "seed": args.seed,
               "gen_seed": args.gen_seed, "split": args.split, "visual": args.visual, "n": len(rows),
               "seconds": round(time.time() - started), "engine": args.engine,
               "max_new_tokens": args.max_new_tokens,
               "cap_hit_share": sum(r["output_tokens"] >= args.max_new_tokens for r in rows) / max(1, len(rows)),
               "request_errors": request_errors, **summarise(rows, args.seed)}  # fmt: skip
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    a = summary["all"]
    sys.stdout.write(
        f"\n{summary['model']}  n={a['n']}  valid {a['valid_rate']:.0%}  composite {a['composite']:.3f} "
        f"[{a['composite_ci95'][0]:.3f}, {a['composite_ci95'][1]:.3f}]  tokens {a['output_tokens_mean']:.0f}  "
        f"commands {a['commands_mean']:.1f}\n"
        f"  {'  '.join(f'{k} {v:.3f}' for k, v in a['scores'].items())}\n"
    )
    if a["failures"]:
        sys.stdout.write("  failed: " + ", ".join(f"{code} {n}" for code, n in a["failures"].items()) + "\n")
    for name, groups in (("category", summary["by_category"]), ("split", summary["by_split"])):
        for key, b in groups.items():
            sys.stdout.write(
                f"  {name} {key:10s} n={b['n']:3d}  valid {b['valid_rate']:.0%}  composite {b['composite']:.3f}\n"
            )


if __name__ == "__main__":
    main()
