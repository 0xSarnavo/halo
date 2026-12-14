"""Recheck saved Mini failures and keep usable negative replies.

    python -m worlds.data.recheck_failed --in failed1.jsonl --in failed2.jsonl --out mini-failed.jsonl
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from pipeline.csv_rebuild.pick_and_pairs import is_claude
from worlds.items.checks import grade_item, resolve_failure


def recheck(paths: list[Path]) -> tuple[list[dict], Counter]:
    """Return one row per usable failed round and counts for every failure code."""
    output, counts = [], Counter()
    for path in paths:
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if is_claude(row.get("critic")):
                raise SystemExit(2)
            prompt = row.get("prompt") or {}
            for number, round_row in enumerate(row.get("rounds") or []):
                reply = round_row.get("reply") or ""
                saved_code = round_row.get("fail_code") or row.get("fail_code")
                if not reply.strip():
                    counts["empty"] += 1
                    continue
                if len(reply) == 2000:
                    counts["cut"] += 1
                    continue
                code = saved_code or resolve_failure(grade_item(reply, prompt), reply)
                if not code:
                    continue
                counts[code] += 1
                output.append({"id": row.get("id") or prompt.get("id"), "prompt": prompt,
                               "reply_text": reply, "fail_code": code, "run": path.parent.name,
                               "round": number, "source_file": str(path), "source_line": line_number})
    return output, counts


def main() -> None:
    """Read failures from repeatable input paths and write usable rows."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="inputs", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, counts = recheck(args.inputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
