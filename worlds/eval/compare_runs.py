"""Compare paired item eval folders and make the final per-seed report.

    python -m worlds.eval.compare_runs --a base/ --b tuned/
    python -m worlds.eval.compare_runs --report --base base1/ base2/ base3/ --tuned tuned1/ tuned2/ tuned3/ --out final-results.json
"""

import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from worlds.eval.run_item_eval import resolve_composite


def read_run(path: Path) -> tuple[dict[str, dict], dict]:
    """Read one eval's prompt rows and summary."""
    rows = {row["id"]: row for line in (path / "items.jsonl").read_text().splitlines()
            if line.strip() for row in [json.loads(line)]}
    summary = json.loads((path / "summary.json").read_text())
    return rows, summary


def stats(rows: list[dict], summary: dict) -> dict:
    """Compute the headline numbers for the supplied rows."""
    n = len(rows)
    budget = summary.get("max_new_tokens") or 0
    return {"n": n, "valid_rate": sum(bool(r["grade"]["gate"]) for r in rows) / max(1, n),
            "composite": statistics.fmean(resolve_composite(r["grade"]) for r in rows) if rows else 0,
            "tokens_per_item": statistics.fmean(r.get("output_tokens") or 0 for r in rows) if rows else 0,
            "cap_hit_share": sum((r.get("output_tokens") or 0) >= budget for r in rows) / max(1, n) if budget else 0,
            "failures": dict(Counter(r.get("failure") for r in rows if r.get("failure"))),
            "by_category": {category: {"n": sum(r.get("category") == category for r in rows),
                                       "valid": sum(bool(r["grade"]["gate"]) for r in rows if r.get("category") == category)}
                            for category in sorted({r.get("category") for r in rows if r.get("category")})},
            "seconds": summary.get("seconds")}


def interval(values: list[float]) -> list[float]:
    """Paired 95% bootstrap interval with 2,000 prompt resamples and seed zero."""
    if not values:
        return [0.0, 0.0]
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(2000))
    return [means[50], means[1950]]


def compare(a: Path, b: Path) -> dict:
    """Join by prompt id and compare the two eval runs."""
    ar, sa = read_run(a)
    br, sb = read_run(b)
    ids = sorted(ar.keys() & br.keys())
    if len(ids) < 0.9 * max(len(ar), len(br)):
        raise ValueError("fewer than 90% of prompt ids are shared")
    left, right = [ar[i] for i in ids], [br[i] for i in ids]
    a_stats, b_stats = stats(left, sa), stats(right, sb)
    differences = [resolve_composite(br[i]["grade"]) - resolve_composite(ar[i]["grade"]) for i in ids]
    ci = interval(differences)
    result = {"a": a_stats, "b": b_stats,
              "b_minus_a": {"composite": statistics.fmean(differences) if differences else 0,
                            "composite_ci95": ci, "valid_rate": b_stats["valid_rate"] - a_stats["valid_rate"]},
              "decision": "KEEP b" if ci[0] > 0 and b_stats["tokens_per_item"] <= 1.2 * a_stats["tokens_per_item"] else "KEEP a"}
    return result


def report(base: list[Path], tuned: list[Path]) -> dict:
    """Compare matching seeds and pool their paired prompts."""
    if len(base) != len(tuned):
        raise ValueError("base and tuned lists must have the same number of seeds")
    seeds = [compare(a, b) for a, b in zip(base, tuned, strict=True)]
    pooled_a, pooled_b, differences = [], [], []
    for a, b in zip(base, tuned, strict=True):
        ar, _ = read_run(a)
        br, _ = read_run(b)
        ids = sorted(ar.keys() & br.keys())
        pooled_a.extend(ar[i] for i in ids)
        pooled_b.extend(br[i] for i in ids)
        differences.extend(resolve_composite(br[i]["grade"]) - resolve_composite(ar[i]["grade"]) for i in ids)
    sa = {"max_new_tokens": read_run(base[0])[1].get("max_new_tokens"),
          "seconds": sum(read_run(path)[1].get("seconds") or 0 for path in base)}
    sb = {"max_new_tokens": read_run(tuned[0])[1].get("max_new_tokens"),
          "seconds": sum(read_run(path)[1].get("seconds") or 0 for path in tuned)}
    a_stats, b_stats = stats(pooled_a, sa), stats(pooled_b, sb)
    ci = interval(differences)
    return {"seeds": seeds, "pooled": {"a": a_stats, "b": b_stats,
            "b_minus_a": {"composite": statistics.fmean(differences) if differences else 0,
                          "composite_ci95": ci, "valid_rate": b_stats["valid_rate"] - a_stats["valid_rate"]},
            "decision": "KEEP b" if ci[0] > 0 and b_stats["tokens_per_item"] <= 1.2 * a_stats["tokens_per_item"] else "KEEP a"}}


def main() -> None:
    """Print one comparison or write a pooled final report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", type=Path)
    parser.add_argument("--b", type=Path)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--base", nargs="+", type=Path)
    parser.add_argument("--tuned", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.report:
        if not args.base or not args.tuned or not args.out:
            parser.error("--report needs --base, --tuned, and --out")
        result = report(args.base, args.tuned)
        args.out.write_text(json.dumps(result, indent=2))
    else:
        if not args.a or not args.b:
            parser.error("pass --a and --b")
        result = compare(args.a, args.b)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
