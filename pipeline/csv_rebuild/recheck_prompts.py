"""Step 0 of the CSV rebuild: re-check the cleaned CSV prompts and split them into waves. Code only, no model calls.

Reads $ITEMS_DATA/csv-clean/prompts.jsonl (never changes it) and writes to --out:
  prompts.jsonl            every kept prompt, with `wave` (pilot, wave1, wave2) and `flags`
  dropped.jsonl            prompts removed here, each with the reason
  waves/<wave>.c<k>.jsonl  the wave's prompts once per candidate k = 1..4, rotated by 3 places each, so
                           item_teach (which picks its 3 examples from the prompt's position) shows every
                           candidate a different set of examples
  recheck.json             counts

Run from the repo root (reads its code, writes nothing there):
  python3 -m pipeline.csv_rebuild.recheck_prompts --prompts $ITEMS_DATA/csv-clean/prompts.jsonl --out $ITEMS_DATA/csv-rebuild
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from worlds.gen.convert_voxel_csv import names_held_out
from worlds.gen.item_prompts import HELD_OUT_SIBLINGS

SEED = 20261206
PILOT, WAVE1 = 50, 450
CANDIDATES = 4
EXAMPLE_SHIFT = 3  # item_teach shows 3 examples per prompt, chosen by the prompt's position in the file
# A request verb the first cleaning left in ("generate a red oak table"): stripped by code, wording otherwise untouched.
_VERB = re.compile(r"^(generate|create|make|build|construct|craft|produce|design|render|draw|sculpt)\s+(me\s+)?(?=(a|an|the)\b)", re.IGNORECASE)
# Things a 16 to 32 block grid cannot show. Only a tag for the report and the gallery: nothing is dropped for it.
_HARD = re.compile(r"photorealistic|hyper.?real|intricate|relief|tattoo|engrav|filigree|logo|text|lettering|"
                   r"fingerprint|scene|landscape|skyline|city\b|village|pattern", re.IGNORECASE)  # fmt: skip


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower().replace("-", " "))).strip()


# Held-out nouns again, this time also catching "go kart", "gokart", "soccerball" and plurals.
_HELD = [(_plain(n), _plain(n).replace(" ", "")) for n in HELD_OUT_SIBLINGS]


def held_out_noun(text: str) -> str | None:
    if names_held_out(text):
        return "names_held_out"
    plain = _plain(text)
    words = set(plain.split())
    for spaced, joined in _HELD:
        if re.search(rf"\b{re.escape(spaced)}(e?s)?\b", plain) or {joined, joined + "s", joined + "es"} & words:
            return spaced
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prompts = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    kept, dropped, seen, report = [], [], set(), Counter()
    for p in prompts:
        text = _VERB.sub("", p["text"]).strip()
        if text != p["text"]:
            report["verb_stripped"] += 1
            p = {**p, "text": text, "text_before": p["text"]}
        noun = held_out_noun(p["text"])
        if noun:
            dropped.append({**p, "why": f"held-out noun: {noun}"})
            continue
        if _plain(p["text"]) in seen:
            dropped.append({**p, "why": "repeat after cleaning"})
            continue
        seen.add(_plain(p["text"]))
        flags = ["hard_for_grid"] if _HARD.search(p["text"]) else []
        kept.append({**p, "flags": flags})
    # One seeded shuffle, grids interleaved, so every prefix (pilot, wave 1, a run stopped early) has the same mix.
    rng = random.Random(SEED)
    by_grid: dict[int, list] = {}
    for p in kept:
        by_grid.setdefault(p["grid"], []).append(p)
    for group in by_grid.values():
        rng.shuffle(group)
    order = sorted(((k + rng.random()) / len(group), p["id"], p) for group in by_grid.values() for k, p in enumerate(group))
    ordered = [p for _, _, p in order]
    for k, p in enumerate(ordered):
        p["wave"] = "pilot" if k < PILOT else "wave1" if k < PILOT + WAVE1 else "wave2"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "waves").mkdir(exist_ok=True)
    (args.out / "prompts.jsonl").write_text("".join(json.dumps(p) + "\n" for p in ordered))
    (args.out / "dropped.jsonl").write_text("".join(json.dumps(p) + "\n" for p in dropped))
    for wave in ("pilot", "wave1", "wave2"):
        rows = [p for p in ordered if p["wave"] == wave]
        for c in range(1, CANDIDATES + 1):
            shift = (EXAMPLE_SHIFT * (c - 1)) % max(1, len(rows))
            turned = rows[-shift:] + rows[:-shift] if shift else rows
            (args.out / "waves" / f"{wave}.c{c}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in turned))
    summary = {"read": len(prompts), "kept": len(ordered), "dropped": dict(Counter(d["why"].split(":")[0] for d in dropped)),
               **report, "flag_hard_for_grid": sum(bool(p["flags"]) for p in ordered),
               "waves": dict(Counter(p["wave"] for p in ordered)), "grids": dict(Counter(p["grid"] for p in ordered)),
               "pilot_grids": dict(Counter(p["grid"] for p in ordered[:PILOT]))}  # fmt: skip
    (args.out / "recheck.json").write_text(json.dumps(summary, indent=1))
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
