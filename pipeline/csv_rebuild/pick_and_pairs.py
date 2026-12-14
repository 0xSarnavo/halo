"""Pick the best candidate per prompt from the judge's scores and write the rebuilt set, the GRPO groups and the
better/worse pairs. Code only: no model call, nothing in a row is written or changed here.

Reads the candidate folders (rows.jsonl from item_teach) and one or more judge files (later files win for a
candidate, so a re-judge after the rescue or fix pass just gets appended). Writes to --out:
  final.jsonl    one row per prompt: the kept item, who made it, who judged it, and `train` (true/false)
  groups.jsonl   every valid candidate of a prompt with its reward: the source for Halo's offline GRPO columns
                 (`prompt`, `completions`, `rewards`); the training-row builder renders the text
  pairs.jsonl    better vs worse item of the same prompt, with the score gap
  report.json    the gate numbers

Refuses (SystemExit) any candidate that is Claude-made or was revised from a Claude critique.

  python3 -m pipeline.csv_rebuild.pick_and_pairs --prompts $ITEMS_DATA/csv-rebuild/prompts.jsonl --out $ITEMS_DATA/csv-rebuild \
      --cand m1=$ITEMS_DATA/csv-rebuild/cand/mistral-1 ... --judge $ITEMS_DATA/csv-rebuild/judge-opus.jsonl [--critics $ITEMS_DATA/csv-rebuild/fix/critic.jsonl]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

MIN_TRAIN_SCORE = 3  # a prompt whose best item scores lower stays in the rebuilt set but is not a training row
PAIR_GAP = 1  # least score gap for a better/worse pair; gap >= 2 is tagged "clear"
CLAUDE = ("claude", "anthropic")
# Who wrote the CSV prompts (the lead, Dec 6): they may be training prompts, credited this way.
PROMPT_CREDIT = "the lead's own CSV dataset, prompts by the lead and non-Claude models"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def is_claude(maker: dict | None) -> bool:
    text = f"{(maker or {}).get('provider', '')} {(maker or {}).get('model', '')}".lower()
    return any(word in text for word in CLAUDE)


def check_clean(key: str, row: dict, critic: dict | None) -> None:
    """Training candidates are made by a non-Claude maker and, if revised, from a non-Claude critic's words."""
    if row.get("comparison_only") or is_claude(row.get("teacher")):
        raise SystemExit(f"{key}/{row['id']}: a Claude-made item is comparison only; take this folder out")
    if is_claude(row.get("critic")) or is_claude(critic):
        raise SystemExit(f"{key}/{row['id']}: revised from a Claude critique, so comparison only; take it out")
    if (row.get("prompt") or {}).get("hint") and critic is None:  # a revision whose critic is not on record
        raise SystemExit(f"{key}/{row['id']}: revised from a hint with no critic on record; pass --critics")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--cand", action="append", required=True, help="key=folder[,folder] with rows.jsonl; repeat")
    parser.add_argument("--judge", type=Path, action="append", required=True, help="judge-*.jsonl; later files win")
    parser.add_argument("--critics", type=Path, help="fix/critic.jsonl from fix_prompts.py (who named the problems)")
    parser.add_argument("--wave", help="only prompts of this wave (pilot, wave1, wave2)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prompts = [p for p in read_jsonl(args.prompts) if not args.wave or p.get("wave") == args.wave]
    cands = {}
    for key, folders in (c.split("=", 1) for c in args.cand):  # several folders (a,b,c) when a run was split
        cands[key] = {r["id"]: r for folder in folders.split(",") for r in read_jsonl(Path(folder) / "rows.jsonl")}
    critics = {(c["id"], c["cand"]): c["critic"] for c in read_jsonl(args.critics)} if args.critics else {}
    for key, rows in cands.items():  # every row, judged or not, failed or not: a Claude hand anywhere stops the build
        for row in rows.values():
            check_clean(key, row, critics.get((row["id"], key)))
    verdicts: dict[str, dict] = {}  # prompt id -> candidate key -> verdict (+ which judge)
    for path in args.judge:
        for row in read_jsonl(path):
            for key, verdict in row["verdicts"].items():
                verdicts.setdefault(row["id"], {})[key] = {**verdict, "judge": row["judge"],
                                                           "kept_by_judge": row.get("best_by_judge") == key}  # fmt: skip
    final, groups, pairs, stats = [], [], [], Counter()
    best_scores, wins = [], Counter()
    for p in prompts:
        scored = []
        for key, rows in cands.items():
            row, verdict = rows.get(p["id"]), verdicts.get(p["id"], {}).get(key)
            if not row or not row.get("item") or not verdict:
                continue
            structure = (row.get("scores") or {}).get("composite_structure") or 0.0
            scored.append(((verdict["score"], verdict["kept_by_judge"], structure, key), key, row, verdict))
        if not scored:
            stats["no_judged_candidate"] += 1
            continue
        scored.sort(key=lambda s: s[0], reverse=True)  # score, then the judge's own keep, then the checker's score
        _, key, row, verdict = scored[0]
        tie = sum(s[3]["score"] == verdict["score"] for s in scored) > 1
        best_scores.append(verdict["score"])
        wins[row["teacher"]["model"]] += 1
        final.append({
            "id": p["id"], "prompt": {k: p[k] for k in ("id", "text", "grid", "airborne", "source")},
            "notes": row.get("notes", ""), "thinking": row.get("thinking", ""), "item": row["item"],
            "teacher": row["teacher"], "candidate": key, "reference": row.get("reference"),
            "critic": critics.get((p["id"], key)),  # the NON-Claude critic whose problems the maker revised from, or null
            "judge": {**verdict["judge"], "score": verdict["score"], "looks_like": verdict["looks_like"],
                      "problems": verdict["problems"]},  # metadata only: never part of the training text
            "pick": {"rule": "judge score, judge keep, structure score", "of": len(scored), "tie": tie,
                     "scores": {s[1]: s[3]["score"] for s in scored}},
            "train": verdict["score"] >= MIN_TRAIN_SCORE, "flags": p.get("flags", []),
            "source": {"prompt_from": p["source"], "prompt_credit": PROMPT_CREDIT,
                       "item_from": f"{row['teacher']['provider']}/{row['teacher']['model']}"}})  # fmt: skip
        groups.append({"id": p["id"], "prompt": final[-1]["prompt"], "judge": verdict["judge"],
                       "candidates": [{"candidate": s[1], "teacher": s[2]["teacher"], "notes": s[2].get("notes", ""),
                                       "item": s[2]["item"], "score": s[3]["score"], "reward": (s[3]["score"] - 1) / 4}
                                      for s in scored]})  # fmt: skip
        for key2, rows2 in cands.items():  # tries that never passed the checker: reward 0, for GRPO only
            failed = rows2.get(p["id"])
            if failed and not failed.get("item") and not is_claude(failed.get("teacher")):
                reply = next((r.get("reply") for r in reversed(failed.get("rounds") or []) if r.get("reply")), None)
                groups[-1]["candidates"].append({"candidate": key2, "teacher": failed["teacher"], "item": None,
                                                 "reply": reply, "score": None, "reward": 0.0, "invalid": True})  # fmt: skip
        worst = scored[-1]
        gap = verdict["score"] - worst[3]["score"]
        if gap >= PAIR_GAP and verdict["score"] >= MIN_TRAIN_SCORE:
            pairs.append({"id": p["id"], "prompt": final[-1]["prompt"], "gap": gap, "clear": gap >= 2,
                          "better": {"candidate": key, "teacher": row["teacher"], "item": row["item"], "score": verdict["score"]},
                          "worse": {"candidate": worst[1], "teacher": worst[2]["teacher"], "item": worst[2]["item"],
                                    "score": worst[3]["score"], "problems": worst[3]["problems"]},
                          "judge": verdict["judge"]})  # fmt: skip
    n = max(1, len(best_scores))
    report = {"prompts": len(prompts), "picked": len(final), **stats,
              "mean_best_score": round(sum(best_scores) / n, 2),
              "share_best_4_or_5": round(sum(s >= 4 for s in best_scores) / n, 3),
              "share_best_2_or_less": round(sum(s <= 2 for s in best_scores) / n, 3),
              "train_rows": sum(r["train"] for r in final), "pairs": len(pairs), "clear_pairs": sum(x["clear"] for x in pairs),
              "kept_by_maker": dict(wins), "weak_ids_file": "weak.txt (best score <= 3: rescue and fix pass)"}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("final.jsonl", final), ("groups.jsonl", groups), ("pairs.jsonl", pairs)):
        (args.out / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (args.out / "weak.txt").write_text("".join(f"{r['id']}\n" for r in final if r["judge"]["score"] <= 3))
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
