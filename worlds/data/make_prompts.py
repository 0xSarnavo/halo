"""Make deterministic train-split generator or CSV-noun prompts for makers.

    python -m worlds.data.make_prompts generator --per-noun 8 --seed-base 1000 --out /tmp/prompts
    python -m worlds.data.make_prompts nouns --nouns nouns.json --per-noun 3 --seed-base 2000 --out /tmp/noun-prompts
"""

import argparse
import json
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from worlds.data.blocklist import find_held_out
from worlds.gen.item_prompts import (COLOURS, MATERIALS, SIZES, NOUNS, Noun, _article, _phrase,
                                     _pick_modifiers, build_item_prompt, resolve_split_nouns)


def write_prompts(rows: list[dict], out: Path) -> None:
    """Write the maker rotations and bare prompts with strict text checks."""
    texts = [row["text"].lower() for row in rows]
    if len(set(texts)) != len(texts) or any(find_held_out(text) for text in texts):
        raise ValueError("duplicate or held-out prompt")
    out.mkdir(parents=True, exist_ok=True)

    def write(name: str, values: list[dict]) -> None:
        (out / name).write_text("".join(json.dumps(row) + "\n" for row in values))

    write("prompts.jsonl", rows)
    for index, offset in enumerate((0, 3, 6), 1):
        rotated = rows[offset:] + rows[:offset]
        if index == 3:
            rotated.sort(key=lambda row: not row["bare"])
        write(f"prompts.c{index}.jsonl", rotated)
    write("bare.jsonl", [row for row in rows if row["bare"]])


def generator(per_noun: int, seed_base: int) -> list[dict]:
    """Collect one bare and distinct modified prompts for every train noun."""
    if per_noun < 1 or seed_base < 100:
        raise ValueError("per-noun must be positive and seed-base must be at least 100")
    names = {noun.name for noun in resolve_split_nouns("train")}
    collected = defaultdict(list)
    seen = set()
    for seed in range(seed_base, seed_base + 1000):
        for index in range(300):
            prompt = build_item_prompt(seed, index, "train")
            if prompt.noun not in names or prompt.category in ("terrain", "terrain_item"):
                continue
            bare = not prompt.modifiers
            current = collected[prompt.noun]
            if prompt.text.lower() in seen or (bare and any(row["bare"] for row in current)):
                continue
            if not bare and sum(not row["bare"] for row in current) >= per_noun - 1:
                continue
            row = asdict(prompt)
            row.update(id=f"gen-{seed}-train-{index}", bare=bare, prompt_style="generator")
            current.append(row)
            seen.add(prompt.text.lower())
        if all(len(collected[name]) == per_noun and any(row["bare"] for row in collected[name]) for name in names):
            break
    else:
        raise ValueError("could not find enough distinct prompts for every noun")
    return [row for name in sorted(names) for row in collected[name]]


def nouns(path: Path, per_noun: int, seed_base: int) -> list[dict]:
    """Phrase short prompts for model-named CSV nouns with the generator's own helper."""
    if per_noun < 1 or seed_base < 100:
        raise ValueError("per-noun must be positive and seed-base must be at least 100")
    rows = []
    for index, record in enumerate(json.loads(path.read_text())):
        noun = Noun(record["name"], "objects", record["grid"], "round", True, False)
        seen = set()
        for j in range(per_noun):
            rng = random.Random(f"{seed_base}:{index}:{j}")
            modifiers = [] if j == 0 else _pick_modifiers(rng, noun, min(j, 2))
            text = _phrase(noun, modifiers)
            if text in seen:
                raise ValueError(f"duplicate noun prompt: {text}")
            seen.add(text)
            rows.append({"id": f"noun-{index}-{j}", "text": text, "grid": noun.grid,
                         "airborne": False, "noun": noun.name, "prompt_style": "csv_noun_short",
                         "bare": j == 0, "seed": seed_base, "split": "train", "category": "objects",
                         "colour_family": None})
    return rows


def main() -> None:
    """Generate and write the selected prompt family."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generator")
    gen.add_argument("--per-noun", type=int, default=8)
    gen.add_argument("--seed-base", type=int, default=1000)
    gen.add_argument("--out", type=Path, required=True)
    named = sub.add_parser("nouns")
    named.add_argument("--nouns", type=Path, required=True)
    named.add_argument("--per-noun", type=int, default=3)
    named.add_argument("--seed-base", type=int, default=2000)
    named.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = generator(args.per_noun, args.seed_base) if args.command == "generator" else nouns(args.nouns, args.per_noun, args.seed_base)
    write_prompts(rows, args.out)
    print(f"{len(rows)} prompts")


if __name__ == "__main__":
    main()
