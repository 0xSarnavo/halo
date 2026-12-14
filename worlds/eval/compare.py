"""Compare plan sets on the same prompts: world-check scores per set, built pages, and a blind A/B page.

python -m worlds.eval.compare --prompts prompts.json --set normal=runs/x/normal --set guide=runs/x/guide --out runs/x/compare
"""

import argparse
import itertools
import json
import random
from pathlib import Path

from worlds.compiler.build import build_scene, render_html
from worlds.eval.ab import build_ab_page
from worlds.format.schema import check_plan, has_errors
from worlds.grader.world_checks import run_world_checks
from worlds.solver.solve import solve


def score_set(prompts: list[dict], plans_dir: Path, pages_dir: Path) -> dict[str, dict]:
    """Per prompt: pass or not, each world check's score, tokens, and the built page's path."""
    pages_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    for prompt in prompts:
        plan_path = plans_dir / f"{prompt['id']}.json"
        meta_path = plans_dir / f"{prompt['id']}.meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        row = {"passed": False, "tokens_out": meta.get("output_tokens"), "rounds": meta.get("rounds")}
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
            if not has_errors(check_plan(plan)):
                world = solve(plan)
                checks = run_world_checks(plan, world, prompt["things"])
                page = pages_dir / f"{prompt['id']}.html"
                page.write_text(render_html(build_scene(world, prompt["text"][:60])))
                row.update(passed=True, page=str(page), checks={c.name: round(c.score, 2) for c in checks},
                           details={c.name: c.detail for c in checks})  # fmt: skip
        rows[prompt["id"]] = row
    return rows


def summarise(rows: dict[str, dict]) -> dict[str, float]:
    """Mean score per check over the plans that passed, plus the pass rate."""
    passed = [r for r in rows.values() if r["passed"]]
    names = sorted({name for r in passed for name in r["checks"]})
    summary = {"pass_rate": round(len(passed) / max(1, len(rows)), 2)}
    for name in names:
        summary[name] = round(sum(r["checks"][name] for r in passed) / max(1, len(passed)), 2)
    summary["overall"] = round(sum(summary[n] for n in names) / max(1, len(names)), 2) if names else 0.0
    return summary


def build_pairs(prompts: list[dict], results: dict[str, dict], per_prompt: int, seed: int = 0) -> list[dict]:
    """Blind pairs: with two sets, every prompt both passed; with more, `per_prompt` random pairs of different sets."""
    rng = random.Random(seed)
    pairs = []
    for p in prompts:
        ready = [name for name in results if results[name][p["id"]]["passed"]]
        combos = list(itertools.combinations(ready, 2))
        if len(results) > 2:
            rng.shuffle(combos)
            combos = combos[:per_prompt]
        for a, b in combos:
            pairs.append({"prompt": p["text"], "a": {"name": a, "page": results[a][p["id"]]["page"]},
                          "b": {"name": b, "page": results[b][p["id"]]["page"]}})  # fmt: skip
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare plan sets on the same prompts.")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--set", action="append", required=True, help="name=plans_dir; two or more")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs-per-prompt", type=int, default=2, help="with more than two sets")
    args = parser.parse_args()
    prompts = json.loads(args.prompts.read_text())
    sets = dict(item.split("=", 1) for item in args.set)
    results = {name: score_set(prompts, Path(d), args.out / name) for name, d in sets.items()}
    report = {"summary": {name: summarise(rows) for name, rows in results.items()}, "rows": results}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    build_ab_page(build_pairs(prompts, results, args.pairs_per_prompt), args.out / "ab.html")
    for name, summary in report["summary"].items():
        print(name, json.dumps(summary))  # noqa: T201


if __name__ == "__main__":
    main()
