"""Blind review of every candidate of a prompt in ONE call: the judge sees the prompt text and one render sheet
per candidate (labelled A, B, C... in a seeded random order), names up to 3 problems for each and scores each 1-5.

The judge only judges. Its words are saved for the gallery and the analysis and are NEVER sent back to a maker:
fixes for training rows use a non-Claude critic (fix_prompts.py). No maker name, model name, item name or
reference picture is shown to the judge.

  --provider claude  Claude through the subscription (Opus by default; Sonnet as the fallback judge)
  --provider codex   GPT-6 Luna or Sol through the Codex subscription: the second, non-Claude judge for the checks

Writes <out>/judge-<tag>.jsonl (one row per prompt, ids already there are skipped) and <out>/sheets/<id>.<cand>.png.

  --single          one picture per call (the pilot's gate 4 check of the all-in-one call), same rubric

Run from the repo root:
  SUBS_CLAUDE_DAILY=4000 uv run -q --no-project --python 3.12 --with numpy python -m pipeline.csv_rebuild.judge_candidates \
      --prompts $ITEMS_DATA/csv-rebuild/prompts.jsonl --wave pilot --out $ITEMS_DATA/csv-rebuild \
      --cand m1=$ITEMS_DATA/csv-rebuild/cand/mistral-1 --cand m2=$ITEMS_DATA/csv-rebuild/cand/mistral-2 ... --tag opus
"""

import argparse
import json
import random
import re
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from worlds.gen import subs
from worlds.items.lowpoly import build_lowpoly
from worlds.items.render import render_sheet

SEED = 20261206
PROMPT_VERSION = "judge-v1"
MODELS = {"claude": "claude-opus-5-5", "codex": "gpt-6-luna"}
LABELS = "ABCDEFGH"
JUDGE = """{n} low-poly 3D models were made for the same prompt: '{prompt}'.
Picture 1 is model A, picture 2 is model B, and so on. Each picture shows one model in 4 views: front-right, back-left, side, top.
Judge each model on its own as a recognisable, well-built object for that prompt: right parts, proportions, colours, nothing missing, floating or in the wrong place. The models are built from small blocks, so ignore detail finer than one block.
Score 1-5: 5 = clearly the thing, nothing important wrong; 4 = clearly the thing, small flaws; 3 = recognisable with a clear flaw; 2 = hard to recognise; 1 = not the thing.
Reply with only JSON:
{{"models": {{"A": {{"looks_like": "3 words", "problems": ["up to 3, most important first, say where"], "score": 1-5}}, "B": ...}}, "best": "A" (the one you would keep; never a tie)}}"""

SINGLE = """A low-poly 3D model was made for the prompt: '{prompt}'.
The picture shows the model in 4 views: front-right, back-left, side, top.
Judge it as a recognisable, well-built object for that prompt: right parts, proportions, colours, nothing missing, floating or in the wrong place. The model is built from small blocks, so ignore detail finer than one block.
Score 1-5: 5 = clearly the thing, nothing important wrong; 4 = clearly the thing, small flaws; 3 = recognisable with a clear flaw; 2 = hard to recognise; 1 = not the thing.
Reply with only JSON: {{"looks_like": "3 words", "problems": ["up to 3, most important first, say where"], "score": 1-5}}"""


def load_rows(folders: str) -> dict:
    """The rows of one candidate; `folders` may name several (a,b,c) when the run was split to go faster."""
    rows = {}
    for folder in folders.split(","):
        path = Path(folder) / "rows.jsonl"
        if path.exists():
            rows.update({r["id"]: r for r in (json.loads(line) for line in path.read_text().splitlines() if line.strip())})
    return rows


def ask(provider: str, model: str, text: str, sheets: list[Path]) -> subs.SubResult:
    with tempfile.TemporaryDirectory() as empty:  # an empty folder: no project instructions reach the judge
        if provider == "claude":
            return subs.run_claude(text, model, cwd=Path(empty), images=[p.read_bytes() for p in sheets])
        return subs.run_codex(text, model, cwd=Path(empty), images=sheets)


def read_reply(text: str, labels: list[str]) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    data = json.loads(match.group(0)) if match else {}
    models = data.get("models") or ({labels[0]: data} if len(labels) == 1 and "score" in data else {})
    out = {}
    for label in labels:
        verdict = models.get(label) or {}
        score = verdict.get("score")
        if not isinstance(score, int | float):
            raise ValueError(f"no score for model {label}: {text[:200]!r}")
        out[label] = {"looks_like": str(verdict.get("looks_like", "")),
                      "problems": [str(p) for p in (verdict.get("problems") or [])][:3],
                      "score": min(5, max(1, round(score)))}  # fmt: skip
    best = data.get("best") if data.get("best") in labels else None
    return {"models": out, "best": best}


def draw(row: dict, path: Path) -> Path:
    """The candidate's render sheet, drawn once; written through a temporary name so a parallel run never reads half."""
    if not path.exists():
        tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        tmp.write_bytes(render_sheet(build_lowpoly(row["item"])))
        tmp.replace(path)
    return path


def judge_one(prompt: dict, cands: dict[str, dict], args: argparse.Namespace, model: str) -> dict | None:
    """One prompt: draw each candidate, shuffle, ask, and map the labels back to candidate keys."""
    keys = [k for k, rows in cands.items() if (rows.get(prompt["id"]) or {}).get("item")]
    if not keys:
        return None
    random.Random(f"{SEED}:{prompt['id']}").shuffle(keys)  # the same order on a rerun, different per prompt
    keys = keys[: len(LABELS)]
    sheets = [draw(cands[k][prompt["id"]], (args.out / "sheets" / f"{prompt['id']}.{k}.png").resolve()) for k in keys]
    judge = {"provider": args.provider, "model": model, "role": "judge", "prompt_version": PROMPT_VERSION}
    if args.single:  # one call per candidate, same rubric
        verdicts, seconds, tokens = {}, [], {"input": 0, "output": 0}
        for key, sheet in zip(keys, sheets, strict=True):
            result = ask(args.provider, model, SINGLE.format(prompt=prompt["text"]), [sheet])
            verdicts[key] = {**read_reply(result.text, ["A"])["models"]["A"], "label": "single"}
            seconds.append(result.seconds)
            tokens["input"] += result.input_tokens
            tokens["output"] += result.output_tokens
        return {"id": prompt["id"], "text": prompt["text"], "judge": {**judge, "mode": "single"}, "order": keys,
                "verdicts": verdicts, "best_by_judge": None, "seconds": round(sum(seconds), 1),
                "seconds_per_call": seconds, "tokens": tokens}  # fmt: skip
    labels = list(LABELS[: len(keys)])
    result = ask(args.provider, model, JUDGE.format(n=len(keys), prompt=prompt["text"]), sheets)
    reply = read_reply(result.text, labels)
    verdicts = {key: {**reply["models"][label], "label": label} for key, label in zip(keys, labels, strict=True)}
    return {"id": prompt["id"], "text": prompt["text"], "judge": judge,
            "order": keys, "verdicts": verdicts, "best_by_judge": dict(zip(labels, keys, strict=True)).get(reply["best"]),
            "seconds": result.seconds, "tokens": {"input": result.input_tokens, "output": result.output_tokens}}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--wave", help="only prompts of this wave (pilot, wave1, wave2)")
    parser.add_argument("--only", type=Path, help="a file of ids, one per line: judge only these (re-judging)")
    parser.add_argument("--cand", action="append", required=True, help="key=folder[,folder] with rows.jsonl; repeat")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", choices=sorted(MODELS), default="claude")
    parser.add_argument("--model")
    parser.add_argument("--tag", default="opus")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--single", action="store_true", help="one picture per call instead of all in one")
    parser.add_argument("--complete", action="store_true", help="skip prompts some maker has not finished yet")
    args = parser.parse_args()
    model = args.model or MODELS[args.provider]
    cands = {key: load_rows(folders) for key, folders in (c.split("=", 1) for c in args.cand)}
    for key, rows in cands.items():  # the judge may look at anything, but say it loudly if a comparison set is in
        if any(r.get("comparison_only") for r in rows.values()):
            sys.stdout.write(f"note: {key} holds comparison-only items; pick_and_pairs.py will refuse them\n")
    prompts = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    only = set(args.only.read_text().split()) if args.only else None
    prompts = [p for p in prompts if (not args.wave or p.get("wave") == args.wave) and (only is None or p["id"] in only)]
    (args.out / "sheets").mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"judge-{args.tag}.jsonl"
    done = {json.loads(line)["id"] for line in out_path.read_text().splitlines() if line.strip()} if out_path.exists() else set()
    todo = [p for p in prompts if p["id"] not in done]
    if args.complete:  # judge as items land: only prompts every maker has finished (a row, valid or failed)
        todo = [p for p in todo if all(p["id"] in rows for rows in cands.values())]

    def safe(prompt: dict) -> dict | None:
        try:
            return judge_one(prompt, cands, args, model)
        except subs.SubscriptionRefused as err:  # cap reached or a usage limit: stop asking, keep what is done
            sys.stdout.write(f"{prompt['id']}: REFUSED {str(err)[:160]}\n")
            return None
        except (ValueError, json.JSONDecodeError) as err:
            sys.stdout.write(f"{prompt['id']}: BAD REPLY {str(err)[:160]}\n")
            return None
        except Exception as err:  # one prompt's failure (a render, a crash) must not stop the others
            sys.stdout.write(f"{prompt['id']}: ERROR {type(err).__name__}: {str(err)[:160]}\n")
            return None

    with ThreadPoolExecutor(args.workers) as pool, out_path.open("a") as out:
        for future in as_completed([pool.submit(safe, p) for p in todo]):  # written as they land: a stop loses little
            row = future.result()
            if row:
                out.write(json.dumps(row) + "\n")
                out.flush()
                scores = {k: v["score"] for k, v in row["verdicts"].items()}
                sys.stdout.write(f"{row['id']}: {scores} keep {row['best_by_judge']} ({row['seconds']} s)\n")
                sys.stdout.flush()


if __name__ == "__main__":
    main()
