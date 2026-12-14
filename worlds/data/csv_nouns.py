"""Ask Mistral for CSV prompt head nouns, then filter and count its raw replies.

    python -m worlds.data.csv_nouns --prompts prompts.jsonl --provider mistral --model mistral-large-4-0 --env-file .env --out nouns-raw.jsonl
    python -m worlds.data.csv_nouns --finish nouns-raw.jsonl --out nouns.json
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from worlds.data.blocklist import find_held_out
from worlds.gen.item_prompts import NOUNS

VAGUE = {"frame", "unit", "set", "model", "piece", "stand", "box", "block", "cluster", "module",
         "node", "container", "figure", "fragment", "study", "complex", "head"}


def read_jsonl(path: Path) -> list[dict]:
    """Read nonempty JSONL rows."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def normalize(noun: str) -> str:
    """Lower-case one maker-named noun and remove a leading article."""
    return re.sub(r"^(?:a|an|the)\s+", "", noun.strip().lower()).strip()


def finish(raw: list[dict]) -> list[dict]:
    """Drop held-out, generator, vague, and singleton names; use majority grid."""
    generator_names = {noun.name for noun in NOUNS}
    grouped = defaultdict(list)
    for batch in raw:
        prompts = {p["id"]: p for p in batch.get("prompts", [])}
        reply = batch.get("reply", "")
        try:
            named = json.loads(reply)
        except json.JSONDecodeError:
            match = re.search(r"\[[\s\S]*\]", reply)
            named = json.loads(match.group()) if match else []
        if not isinstance(named, list):
            continue
        for result in named:
            if not isinstance(result, dict) or result.get("id") not in prompts or not isinstance(result.get("noun"), str):
                continue
            noun = normalize(result["noun"])
            if not noun or noun in generator_names or noun in VAGUE or find_held_out(noun):
                continue
            grouped[noun].append(prompts[result["id"]])
    output = []
    for noun, prompts in grouped.items():
        distinct = {p["id"]: p for p in prompts}
        if len(distinct) < 2:
            continue
        grid = Counter(p["grid"] for p in distinct.values()).most_common(1)[0][0]
        output.append({"name": noun, "grid": grid, "csv_prompts": sorted(distinct)})
    return sorted(output, key=lambda row: (-len(row["csv_prompts"]), row["name"]))


def call(args) -> None:
    """Batch prompts through the named Mistral maker, resuming by id."""
    from worlds.gen.teach import chat, read_env_file

    if args.provider != "mistral":
        raise ValueError("the CSV noun maker must be Mistral")
    read_env_file(args.env_file)
    prompts = read_jsonl(args.prompts)
    if any(find_held_out(p["text"]) for p in prompts):
        raise ValueError("held-out noun in a CSV prompt")
    done = {p["id"] for batch in read_jsonl(args.out) for p in batch.get("prompts", [])} if args.out.exists() else set()
    pending = [p for p in prompts if p["id"] not in done]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as out:
        for start in range(0, len(pending), 50):
            batch = pending[start:start + 50]
            request = [{"id": p["id"], "text": p["text"]} for p in batch]
            messages = [{"role": "user", "content": "For each prompt, name the main thing in 1 to 3 words. Reply only with a JSON list of {id, noun} objects.\n" + json.dumps(request)}]
            reply, _, _ = chat(args.provider, args.model, messages)
            out.write(json.dumps({"prompts": batch, "reply": reply, "teacher_model": args.model}) + "\n")
            out.flush()


def main() -> None:
    """Call the maker or filter its saved responses."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--provider", default="mistral")
    parser.add_argument("--model", default="mistral-large-4-0")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--finish", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.finish:
        result = finish(read_jsonl(args.finish))
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(len(result), "nouns")
    elif args.prompts:
        call(args)
    else:
        parser.error("pass --prompts or --finish")


if __name__ == "__main__":
    main()
