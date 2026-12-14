"""Select clean training rows with the fixed step 05 rules, or audit contamination.

    python -m worlds.data.select_rows --master master.jsonl --out selected.jsonl --report selection-report.json
    python -m worlds.data.select_rows --contamination --selected selected.jsonl --eval-seeds 0-9 --n 300 --out contamination.json
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from pipeline.csv_rebuild.pick_and_pairs import is_claude
from worlds.data.blocklist import find_held_out, strings
from worlds.gen.item_prompts import generate_item_prompts, resolve_split_nouns
from worlds.items.voxels import voxelize


def read_jsonl(path: Path) -> list[dict]:
    """Read nonempty JSONL rows."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def exclude(row: dict, reason: str) -> None:
    """Mark the first failing rule and leave all other fields untouched."""
    if row.get("split") is None:
        row["split"] = "excluded"
        row["use"] = "none"
        row["exclude_reason"] = reason


def _same_prompt(row: dict) -> tuple[str, int]:
    """Normalize article and case for prompt caps and dedup."""
    text = re.sub(r"^(?:a|an|the)\s+", "", (row.get("prompt_text") or "").lower().strip())
    return text, row.get("grid")


def _rank(row: dict) -> tuple:
    """Score and structure order for caps."""
    return row.get("judge_score") or 0, row.get("structure") or 0


def select(rows: list[dict], *, short_csv_only: bool = False) -> tuple[list[dict], dict]:
    """Apply every exclusion and cap in order, with seed 42 for ties."""
    rng = random.Random(42)
    for row in rows:
        if row.get("split") is not None:
            raise ValueError("input master rows must have null split")
        if is_claude({"model": row.get("critic_model") or ""}):
            raise SystemExit(2)
        if not row.get("comparison_only") and not row.get("teacher_model"):
            raise SystemExit(2)
        if (short_csv_only and row.get("prompt_style") == "csv_long"
                and 0 < len((row.get("prompt_text") or "").split()) <= 6):
            row["prompt_style"] = "csv_short"
        if row.get("comparison_only"):
            exclude(row, "comparison_only")
        elif row.get("valid") is not True:
            exclude(row, "invalid")
        else:
            hit = next(((word, field) for field, text in strings(row)
                        for word in find_held_out(text)), None)
            if hit:
                exclude(row, f"held_out:{hit[0]}:{hit[1]}")
            elif (row.get("example_copy") or 0) >= 0.8:
                exclude(row, "example_copy")
            elif row.get("prompt_style") == "terrain":
                exclude(row, "terrain")
            elif short_csv_only and row.get("prompt_style") == "csv_long":
                exclude(row, "csv_prompt_length")
            elif (row.get("tok_answer") or 0) > 2500 or (row.get("tok_thinking") or 0) > 4000 or sum(row.get(k) or 0 for k in ("tok_prompt", "tok_thinking", "tok_answer")) > 6500:
                exclude(row, "over_token_cap")
            elif row.get("judge_score") is None:
                exclude(row, "unjudged")
            elif row["judge_score"] < 4:
                exclude(row, "score_below_4")
    active = [row for row in rows if row.get("split") is None]
    dedup = defaultdict(list)
    for row in active:
        dedup[_same_prompt(row)].append(row)
    for group in dedup.values():
        kept = []
        for row in sorted(group, key=_rank, reverse=True):
            cells = set(voxelize(row["item"]).cells)
            duplicate = next((other for other in kept if cells and
                              len(cells & other[1]) / len(cells | other[1]) >= 0.9), None)
            if duplicate:
                exclude(row, f"duplicate_of:{duplicate[0]['row_id']}")
            else:
                kept.append((row, cells))
    by_prompt = defaultdict(list)
    for row in rows:
        if row.get("split") is None:
            by_prompt[_same_prompt(row)].append(row)
    for group in by_prompt.values():
        cap = 3 if any(r.get("prompt_style") == "generator" and (r.get("bare") or
                          (r.get("prompt_text") or "").lower().strip() in ("a " + str(r.get("noun")), "an " + str(r.get("noun")))) for r in group) else 2
        chosen = []
        while group and len(chosen) < cap:
            row = max(group, key=lambda r: ((r.get("judge_score") or 0),
                                            r.get("teacher_model") not in {c.get("teacher_model") for c in chosen},
                                            r.get("structure") or 0))
            group.remove(row)
            chosen.append(row)
        for row in group:
            exclude(row, "prompt_cap")
    by_noun = defaultdict(list)
    for row in rows:
        if row.get("split") is None and row.get("noun"):
            by_noun[row["noun"]].append(row)
    for group in by_noun.values():
        rng.shuffle(group)
        for row in sorted(group, key=lambda r: r.get("judge_score") or 0, reverse=True)[15:]:
            exclude(row, "noun_cap")
    while True:
        kept = [row for row in rows if row.get("split") is None]
        makers = Counter(row.get("teacher_model") for row in kept)
        if not kept or max(makers.values()) / len(kept) <= 0.6:
            break
        model = makers.most_common(1)[0][0]
        other_prompts = {_same_prompt(row) for row in kept if row.get("teacher_model") != model}
        removable = [row for row in kept if row.get("teacher_model") == model and
                     _same_prompt(row) in other_prompts]
        if not removable:
            break
        exclude(min(removable, key=_rank), "maker_cap")
    for style, cap, reason in (("csv_long", 0.33, "style_cap"), ("ext", 0.20, "ext_cap")):
        kept = [row for row in rows if row.get("split") is None]
        candidates = [row for row in kept if (row.get("prompt_style") == style if style == "csv_long" else row.get("set") == style)]
        if kept and len(candidates) / len(kept) > cap:
            excess = int((len(candidates) - cap * len(kept)) / (1 - cap))
            while excess < len(kept) and (len(candidates) - excess) / (len(kept) - excess) > cap:
                excess += 1
            rng.shuffle(candidates)
            for row in sorted(candidates, key=_rank)[:excess]:
                exclude(row, reason)
    for row in rows:
        if row.get("split") is None:
            row["split"] = "train"
            row["use"] = "sft"
    kept = [row for row in rows if row["split"] == "train"]
    if any(not row.get("teacher_model") or row.get("comparison_only") or
           any(find_held_out(text) for _, text in strings(row)) for row in kept):
        raise SystemExit(2)
    nouns = Counter(row.get("noun") for row in kept if row.get("noun"))
    train_nouns = {noun.name for noun in resolve_split_nouns("train")}
    noun_counts = {noun: nouns[noun] for noun in sorted(train_nouns | set(nouns))}
    report = {"total": len(rows), "train": len(kept), "by_reason": dict(Counter(row.get("exclude_reason") for row in rows if row["split"] == "excluded")),
              "by_style": dict(Counter(row.get("prompt_style") for row in kept)),
              "by_maker": dict(Counter(row.get("teacher_model") for row in kept)),
              "by_score": dict(Counter(row.get("judge_score") for row in kept)),
              "by_category": dict(Counter(row.get("category") for row in kept)),
              "by_noun": noun_counts, "missing_train_nouns": sorted(train_nouns - set(nouns))}
    return rows, report


def contamination(rows: list[dict], seeds: str, n: int) -> dict:
    """Compare kept train prompts with fresh held-out prompt text."""
    low, high = map(int, seeds.split("-", 1))
    train = [row for row in rows if row.get("split") == "train"]
    train_texts = {(row.get("prompt_text") or "").lower() for row in train}
    evals = [prompt for seed in range(low, high + 1) for prompt in generate_item_prompts(seed, n, "held_out")]
    stripped_train = {re.sub(r"\b" + re.escape(row.get("noun") or "") + r"\b", "", (row.get("prompt_text") or "").lower())
                      for row in train if row.get("noun")}
    return {"train_prompts": len(train_texts), "eval_prompts": len(evals),
            "exact_text_matches": sum(p.text.lower() in train_texts for p in evals),
            "held_out_hits_in_train": sum(bool(find_held_out(row.get("prompt_text") or "")) for row in train),
            "noun_removed_matches": sum(bool(p.noun and re.sub(r"\b" + re.escape(p.noun) + r"\b", "", p.text.lower()) in stripped_train) for p in evals)}


def main() -> None:
    """Run selection or contamination mode."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--master", type=Path)
    parser.add_argument("--selected", type=Path)
    parser.add_argument("--contamination", action="store_true")
    parser.add_argument("--eval-seeds", default="0-9")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--short-csv-only", action="store_true",
                        help="keep CSV prompts of one to six words without a CSV share cap")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.contamination:
        if not args.selected:
            parser.error("--contamination needs --selected")
        report = contamination(read_jsonl(args.selected), args.eval_seeds, args.n)
        args.out.write_text(json.dumps(report, indent=2))
    else:
        if not args.master or not args.report:
            parser.error("selection needs --master and --report")
        rows, report = select(read_jsonl(args.master), short_csv_only=args.short_csv_only)
        args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
        args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
