"""Strict held-out scan for item training data.

    python -m worlds.data.blocklist --scan-prompts prompts.jsonl
    python -m worlds.data.blocklist --scan-file sft-train.jsonl
    python -m worlds.data.blocklist --report master.jsonl
"""

import argparse
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from worlds.gen.item_prompts import HELD_OUT_SIBLINGS

DATA_FILE = Path(__file__).with_suffix(".json")


@lru_cache(maxsize=4)
def load_terms(path: Path = DATA_FILE) -> list[dict]:
    """Load the complete approved list, refusing unanswered names."""
    rows = json.loads(path.read_text())
    if {row["noun"] for row in rows} != set(HELD_OUT_SIBLINGS) or len(rows) != 60:
        raise ValueError("blocklist must have exactly the 60 held-out nouns")
    if any(row.get("ask") for row in rows):
        raise ValueError("blocklist has unresolved ask entries")
    return rows


def _term_pattern(term: str) -> re.Pattern:
    """Match a term with optional internal separators and a plural ending."""
    pieces = re.split(r"[\s-]+", term.lower())
    return re.compile(r"(?<![a-z0-9])" + r"[\s-]*".join(map(re.escape, pieces)) + r"(?:es|s)?(?![a-z0-9])")


@lru_cache(maxsize=1)
def _patterns() -> list[tuple[str, list[tuple[str, re.Pattern]]]]:
    """Keep a cheap literal prefilter beside each exact boundary pattern."""
    return [(row["noun"], [(re.sub(r"[\s-]", "", term.lower()), _term_pattern(term))
                           for term in (row["noun"], *row["forms"], *row["near"])])
            for row in load_terms()]


@lru_cache(maxsize=100000)
def find_held_out(text: str) -> list[str]:
    """Return each held-out noun named in text, including near names."""
    hits = []
    text = text.lower()
    compact = re.sub(r"[\s-]", "", text)
    for noun, patterns in _patterns():
        if any(literal in compact and pattern.search(text) for literal, pattern in patterns):
            hits.append(noun)
    return hits


def strings(value: object, prefix: str = "$") -> list[tuple[str, str]]:
    """Walk every string value of a JSON row, with a field path."""
    if isinstance(value, str):
        return [(prefix, value)]
    if isinstance(value, dict):
        return [item for key, val in value.items() for item in strings(val, f"{prefix}.{key}")]
    if isinstance(value, list):
        return [item for i, val in enumerate(value) for item in strings(val, f"{prefix}[{i}]")]
    return []


def scan(value: object) -> list[str]:
    """Find held-out terms in every string field of a JSON value."""
    return sorted({hit for _, text in strings(value) for hit in find_held_out(text)})


def main() -> None:
    """Scan a JSONL file, optionally grouping hits by word and field."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--report", type=Path)
    group.add_argument("--scan-prompts", type=Path)
    group.add_argument("--scan-file", type=Path)
    args = parser.parse_args()
    path = args.report or args.scan_prompts or args.scan_file
    load_terms()
    words, fields = Counter(), Counter()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        values = [("text", row.get("text", ""))] if args.scan_prompts else strings(row)
        for field, value in values:
            for hit in find_held_out(value):
                words[hit] += 1
                fields[field] += 1
    print(f"{sum(words.values())} hits")
    if args.report:
        print(json.dumps({"by_word": words, "by_field": fields}, indent=2))
    if words and not args.report:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
