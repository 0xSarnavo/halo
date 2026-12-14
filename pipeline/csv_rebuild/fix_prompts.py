"""The fix pass for training rows: a NON-Claude vision critic looks at the kept item's render and names its
problems; this script turns them into a teacher-only `hint`, and item_teach then asks the item's own maker to
revise once (`--critiques 0`, the hint pattern proven in $ITEMS_DATA/refine10).

Claude's review is never read here: the hint holds only the kept item and the non-Claude critic's words. A Claude
critic is refused. The judge then compares the old and the revised item blind, and the better one is kept.

Reads <rebuild>/final.jsonl and the ids to fix (weak.txt, or a file of ids). Writes to <rebuild>/fix/:
  prompts-<maker provider>.jsonl  the prompts with the hint, one file per maker, same ids
  critic.jsonl                    id, cand ("fix-<maker provider>"), the critic (provider, model), its verdict
  <id>.png                        the sheet the critic saw

Run from the repo root:
  uv run -q --no-project --python 3.12 --with numpy python -m pipeline.csv_rebuild.fix_prompts --rebuild $ITEMS_DATA/csv-rebuild \
      --ids $ITEMS_DATA/csv-rebuild/weak.txt --critic-provider meta --critic-model muse-spark-1.3 --env-file .env
  then, per maker file:
  ... python -m worlds.gen.item_teach --prompts $ITEMS_DATA/csv-rebuild/fix/prompts-mistral.jsonl --provider mistral \
      --critiques 0 --out $ITEMS_DATA/csv-rebuild/cand/fix-mistral --workers 16 --env-file .env
"""

import argparse
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from worlds.gen import subs
from worlds.gen.item_teach import CRITIC_TEXT, REVISE_TEXT, _read_verdict, critique
from worlds.gen.teach import read_env_file
from worlds.items.lowpoly import build_lowpoly
from worlds.items.render import render_sheet

NOT_ALLOWED = ("claude", "anthropic")
MIN_SCORE, MAX_SCORE = 3, 3  # fix items the judge scored 3: recognisable with a clear flaw. Lower ones go to rescue.
HINT = (
    "Start from this first version of the item:\n{item}\n"
    "A reviewer looked at renders of it (front-right, back-left, side, top). It looks like: {looks_like}. Problems:\n"
    "{problems}\n" + REVISE_TEXT
)


def ask_critic(png_path: Path, text: str, provider: str, model: str) -> dict:
    if provider == "codex":  # GPT-6 Luna or Sol through the subscription, with the picture attached
        with tempfile.TemporaryDirectory() as empty:
            result = subs.run_codex(CRITIC_TEXT.format(prompt=text), model, cwd=Path(empty), images=[png_path])
        return _read_verdict(result.text)
    return critique(png_path.read_bytes(), text, provider, model)[0]  # an API critic: meta, mistral, nebius


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--critic-provider", required=True)
    parser.add_argument("--critic-model", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    if any(word in f"{args.critic_provider} {args.critic_model}".lower() for word in NOT_ALLOWED):
        raise SystemExit("a Claude critic makes the revised item comparison only: use meta, codex, mistral or nebius")
    if args.env_file:
        read_env_file(args.env_file)
    out = args.rebuild / "fix"
    out.mkdir(parents=True, exist_ok=True)
    wanted = set(args.ids.read_text().split())
    rows = [json.loads(line) for line in (args.rebuild / "final.jsonl").read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r["id"] in wanted and MIN_SCORE <= r["judge"]["score"] <= MAX_SCORE]

    def one(row: dict) -> dict | None:
        png = (out / f"{row['id']}.png").resolve()
        png.write_bytes(render_sheet(build_lowpoly(row["item"])))
        try:
            verdict = ask_critic(png, row["prompt"]["text"], args.critic_provider, args.critic_model)
        except (RuntimeError, ValueError) as err:
            sys.stdout.write(f"{row['id']}: critic failed: {str(err)[:160]}\n")
            return None
        if not verdict["problems"]:
            return None  # nothing named: leave the item as it is
        problems = "\n".join(f"{k}. {p}" for k, p in enumerate(verdict["problems"], 1))
        hint = HINT.format(item=json.dumps(row["item"], separators=(",", ":")), looks_like=verdict["looks_like"],
                           problems=problems)  # fmt: skip
        return {"prompt": {**row["prompt"], "hint": hint}, "maker": row["teacher"]["provider"],
                "critic": {"id": row["id"], "cand": f"fix-{row['teacher']['provider']}", "verdict": verdict,
                           "critic": {"provider": args.critic_provider, "model": args.critic_model, "role": "critic"}}}  # fmt: skip

    with ThreadPoolExecutor(args.workers) as pool:
        made = [m for m in pool.map(one, rows) if m]
    for maker in sorted({m["maker"] for m in made}):
        (out / f"prompts-{maker}.jsonl").write_text(
            "".join(json.dumps(m["prompt"]) + "\n" for m in made if m["maker"] == maker)
        )
    with (out / "critic.jsonl").open("a") as f:
        f.writelines(json.dumps(m["critic"]) + "\n" for m in made)
    sys.stdout.write(f"{len(made)} of {len(rows)} items get a fix request; critic {args.critic_provider}/{args.critic_model}\n")


if __name__ == "__main__":
    main()
