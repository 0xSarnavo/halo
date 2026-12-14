"""Inkling 2 Mini on the CSV-rebuild prompts, in three phases (phase 1 runs through item_teach; this does 2 and 3).

Phase 1 (item_teach, one shot, no repairs, no retries, two runs):
    item_teach --prompts <csv-rebuild prompts> --provider modal-inkling --repairs 0 --critiques 0 --out one-shot-<k>
Phase 2 (review): per prompt, ONE GPT-6 Sol call (Codex) sees both one-shot items, each as its render sheet AND
    its shape commands; Sol scores both, picks the better one and lists every fix it needs, naming commands -> review.jsonl
    (a prompt with one valid one-shot gets that one reviewed alone; none valid -> skipped).
Phase 3 (rebuild): Mini rebuilds the picked one-shot once from Sol's notes (one shot, no repairs) -> rebuild.jsonl

Run from the repo root (data in $ITEMS_DATA/csv-mini2, prompts from $ITEMS_DATA/csv-rebuild):
    uv run -q --no-project --python 3.12 --with numpy python -m pipeline.mini.phases review [--workers 3]
    uv run -q --no-project --python 3.12 --with numpy python -m pipeline.mini.phases rebuild [--workers 8]
Both resume (rows written are skipped). A resting Codex stops the review pass; run it again after the reset.
With --follow, each phase runs alongside the one before it: review takes a prompt as soon as both one-shots are written
(or phase1.done exists), rebuild takes a prompt as soon as its review is written; a resting Codex pauses new reviews (checked
every minute, no call while the guard rests) instead of stopping. review writes review.done when phase 1 is done and nothing is left; rebuild then stops.
"""

import argparse
import json
import re
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path

from worlds.format.schema import format_issues, has_errors
from worlds.gen import item_teach, subs
from worlds.gen.item_teach import Teaching, ask_maker, build_messages, load_examples
from worlds.gen.teach import read_env_file
from worlds.items.checks import grade_item, resolve_failure
from worlds.items.format import check_item_voxels, parse_item
from worlds.items.lowpoly import build_lowpoly
from worlds.items.render import render_sheet
from worlds.items.voxels import voxelize

from pipeline.paths import DATA, ENV_FILE

MINI = DATA / "csv-mini2"
PROMPTS = DATA / "csv-rebuild" / "prompts.jsonl"
CRITIC = ("codex", "gpt-6-sol")
MAKER = ("modal-inkling", "thinkingmachines/Inkling-2-Mini")
ASK = """You review low-poly 3D items built from shape commands (format item.v1: box, sphere, cylinder, cone, wedge, line on a voxel grid; y is up, the front is at +x). The prompt is: '{prompt}'.
{items}
Each picture shows 4 views of one item: front-right, back-left, side, top.
{task}
Reply with only JSON: {{"pick": {pick_hint}, "scores": {{{score_keys}}}, "looks_like": "3 words about the picked item", "fixes": ["every fix the picked item needs, most important first, one per entry; name the part or command to change and how (e.g. 'the rear wheel cylinder: radius 2 -> 3', 'add a handle: a line from ... to ...')"]}}"""


def jl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def review_one(prompt: dict, shots: dict) -> dict:
    """One Sol call: both valid one-shots (pictures + commands) -> scores, pick, fixes for the pick."""
    keys = list(shots)  # e.g. ["A", "B"] mapped to runs
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        images, blocks = [], []
        for n, key in enumerate(keys, 1):
            item = shots[key]["item"]
            (folder / f"{key}.png").write_bytes(render_sheet(build_lowpoly(item, voxelize(item))))
            images.append(folder / f"{key}.png")
            blocks.append(f"Item {key} (picture {n}) commands:\n{json.dumps(item, separators=(',', ':'))}")
        task = ("Score each item 1-5 for how well it matches the prompt (right parts, proportions, colours, nothing "
                "missing or floating), pick the better one, and list fixes for the picked one."
                if len(keys) > 1 else "Score the item 1-5 for how well it matches the prompt and list fixes for it.")  # fmt: skip
        text = ASK.format(prompt=prompt["text"], items="\n\n".join(blocks), task=task,
                          pick_hint=" or ".join(f'"{k}"' for k in keys), score_keys=", ".join(f'"{k}": 1-5' for k in keys))  # fmt: skip
        with item_teach._SUB_LOCKS["codex"]:
            result = subs.run_codex(text, CRITIC[1], cwd=folder, images=images)
    match = re.search(r"\{.*\}", result.text, re.S)
    verdict = json.loads(match.group(0)) if match else {}
    pick = verdict.get("pick") if verdict.get("pick") in shots else keys[0]
    return {"id": prompt["id"], "shown": {k: shots[k]["run"] for k in keys}, "pick": shots[pick]["run"],
            "scores": {shots[k]["run"]: (verdict.get("scores") or {}).get(k) for k in keys},
            "looks_like": verdict.get("looks_like", ""), "fixes": [str(f) for f in (verdict.get("fixes") or [])],
            "critic": {"provider": CRITIC[0], "model": CRITIC[1], "sees": "render sheet + commands"},
            "tokens": {"input": result.input_tokens, "output": result.output_tokens}, "raw": "" if match else result.text[:400]}  # fmt: skip


def revise_text(review: dict) -> str:
    fixes = "\n".join(f"{k}. {f}" for k, f in enumerate(review["fixes"], 1)) or "none named"
    return (f"A reviewer looked at renders and the commands of your item. It looks like: {review['looks_like']}. "
            f"Score {review['scores'].get(review['pick'])}/5. Fixes:\n{fixes}\n{item_teach.REVISE_TEXT}")  # fmt: skip


def rebuild_one(shot: dict, review: dict, index: int, examples, teaching: Teaching) -> dict:
    prompt = shot["prompt"]
    first_reply = (shot["rounds"][0].get("reply") if shot.get("rounds") else None) or \
        f"{shot.get('notes', '')}\n{json.dumps(shot['item'])}"  # fmt: skip
    messages = build_messages(prompt, examples, index)
    messages += [{"role": "assistant", "content": first_reply}, {"role": "user", "content": revise_text(review)}]
    reply, used_in, used_out, thinking = ask_maker(teaching, messages)[:4]
    item, issues = parse_item(reply) if reply.strip() else (None, [])
    if item is not None and not issues:
        issues, _ = check_item_voxels(item, prompt.get("airborne"), prompt.get("grid"))
    valid = item is not None and not has_errors(issues)
    return {"id": shot["id"], "prompt": prompt, "item": item if valid else None, "valid": valid, "from_run": review["pick"],
            "issues": format_issues(issues) if issues else ("" if reply.strip() else "the model returned no answer text"),
            "reply": "" if valid else reply, "fail_code": None if valid else resolve_failure(grade_item(reply, prompt), reply), "notes": reply[: reply.find("{")].strip() if valid else "",
            "thinking": thinking, "teacher": {"provider": MAKER[0], "model": MAKER[1]}, "critic": review["critic"],
            "review": {k: review[k] for k in ("scores", "looks_like", "fixes")},
            "tokens": {"input": used_in, "output": used_out}, "comparison_only": False}  # fmt: skip


def ready_reviews(prompts: list[dict], done: set) -> list[tuple]:
    rows = {k: {r["id"]: r for r in jl(MINI / f"one-shot-{k}" / "rows.jsonl")} for k in (1, 2)}
    finished = (MINI / "phase1.done").exists()
    todo = []
    for p in prompts:
        pid = p["id"]
        both_valid = all(rows[k].get(pid, {}).get("item") for k in (1, 2))
        if pid in done or not (finished or both_valid):  # Sol picks from two real items; a failed try waits for its retry
            continue
        valid = [(f"run-{k}", rows[k][pid]) for k in (1, 2) if rows[k].get(pid, {}).get("item")]
        if valid:
            todo.append((pid, {"AB"[n]: {"run": run, "item": row["item"]} for n, (run, row) in enumerate(valid)}, p))
    return todo


def ready_rebuilds(done: set) -> list[tuple]:
    rows = {f"run-{k}": {r["id"]: r for r in jl(MINI / f"one-shot-{k}" / "rows.jsonl") if r.get("item")} for k in (1, 2)}
    return [(rv["id"], rv, rows[rv["pick"]][rv["id"]]) for rv in jl(MINI / "review.jsonl")
            if rv["id"] not in done and rv["id"] in rows.get(rv["pick"], {})]  # fmt: skip


def follow(phase: str, workers: int, out: Path, submit) -> None:
    """Keep `workers` calls busy, taking newly ready prompts every 30 s, until the phase before is finished."""
    done = {r["id"] for r in jl(out)}
    tries: dict = {}
    pause_until = 0.0
    running: dict = {}
    with ThreadPoolExecutor(workers) as pool, out.open("a") as f:
        while True:
            if time.time() >= pause_until:
                ready = ready_reviews(jl(PROMPTS), done) if phase == "review" else ready_rebuilds(done)
                for job in ready:
                    if len(running) >= workers * 2:
                        break
                    if job[0] not in running.values() and tries.get(job[0], 0) < 3:
                        running[pool.submit(submit, job)] = job[0]
            if not running:
                upstream_done = (MINI / ("phase1.done" if phase == "review" else "review.done")).exists()
                left = ready_reviews(jl(PROMPTS), done) if phase == "review" else ready_rebuilds(done)
                if upstream_done and not [j for j in left if tries.get(j[0], 0) < 3]:
                    if phase == "review":
                        (MINI / "review.done").touch()
                    print(f"{phase}: finished, {len(done)} written", flush=True)
                    return
                time.sleep(30)
                continue
            finished, _ = wait(running, timeout=30, return_when=FIRST_COMPLETED)
            for fut in finished:
                pid = running.pop(fut)
                try:
                    f.write(json.dumps(fut.result()) + "\n")
                    f.flush()
                    done.add(pid)
                except subs.SubscriptionTimeout as err:  # one slow call: counts as a try, no pause
                    tries[pid] = tries.get(pid, 0) + 1
                    print(f"{pid}: TIMEOUT (try {tries[pid]}) {err}", flush=True)
                except subs.SubscriptionRefused as err:
                    if time.time() >= pause_until:
                        print(f"PAUSED {err}; checking again every minute (no Codex call while it rests)", flush=True)
                    pause_until = time.time() + 60
                except Exception as err:  # one bad call must not lose the rest
                    tries[pid] = tries.get(pid, 0) + 1
                    print(f"{pid}: ERROR (try {tries[pid]}) {type(err).__name__}: {str(err)[:160]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("review", "rebuild"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--follow", action="store_true", help="run alongside the phase before, until it is finished")
    parser.add_argument("--retry-failed", action="store_true", help="rebuild: set failed rebuilds aside and rebuild them again")
    args = parser.parse_args()
    read_env_file(ENV_FILE)
    prompts = jl(PROMPTS)
    order = {p["id"]: k for k, p in enumerate(prompts)}
    if args.follow:
        if args.phase == "review":
            follow("review", args.workers, MINI / "review.jsonl", lambda job: review_one(job[2], job[1]))
        else:
            teaching = Teaching(MAKER[0], MAKER[1], CRITIC[0], CRITIC[1], MINI, repairs=0, critiques=0, max_tokens=32000)
            examples = load_examples()
            follow("rebuild", args.workers, MINI / "rebuild.jsonl",
                   lambda job: rebuild_one(job[2], job[1], order.get(job[0], 0), examples, teaching))  # fmt: skip
        return
    runs = {f"run-{k}": {r["id"]: r for r in jl(MINI / f"one-shot-{k}" / "rows.jsonl") if r.get("item")} for k in (1, 2)}
    if args.phase == "review":
        out = MINI / "review.jsonl"
        done = {r["id"] for r in jl(out)}
        todo = []
        for p in prompts:
            valid = [(run, rows[p["id"]]) for run, rows in runs.items() if p["id"] in rows]
            if p["id"] in done or not valid:
                continue
            todo.append((p, {"AB"[n]: {"run": run, "item": row["item"]} for n, (run, row) in enumerate(valid)}))
        print(f"review: {len(todo)} prompts to review, {len(done)} done", flush=True)
        with ThreadPoolExecutor(args.workers) as pool, out.open("a") as f:
            futures = {pool.submit(review_one, p, shots): p["id"] for p, shots in todo}
            for fut in as_completed(futures):
                try:
                    f.write(json.dumps(fut.result()) + "\n")
                    f.flush()
                except subs.SubscriptionRefused as err:
                    print(f"PAUSED {err}; stopping this pass", flush=True)
                    pool.shutdown(wait=True, cancel_futures=True)
                    break
                except Exception as err:  # one bad call must not lose the rest
                    print(f"{futures[fut]}: ERROR {type(err).__name__}: {str(err)[:160]}", flush=True)
    else:
        reviews = {r["id"]: r for r in jl(MINI / "review.jsonl")}
        out = MINI / "rebuild.jsonl"
        if args.retry_failed:  # failed rebuilds move to rebuild-failed.jsonl (kept) and are rebuilt again
            rows = jl(out)
            with (MINI / "rebuild-failed.jsonl").open("a") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows if not r.get("valid"))
            out.write_text("".join(json.dumps(r) + "\n" for r in rows if r.get("valid")))
        done = {r["id"] for r in jl(out)}
        todo = [(runs[rv["pick"]][pid], rv) for pid, rv in reviews.items() if pid not in done and pid in runs[rv["pick"]]]
        teaching = Teaching(MAKER[0], MAKER[1], CRITIC[0], CRITIC[1], MINI, repairs=0, critiques=0, max_tokens=32000)
        examples = load_examples()
        print(f"rebuild: {len(todo)} to rebuild, {len(done)} done", flush=True)
        with ThreadPoolExecutor(args.workers) as pool, out.open("a") as f:
            futures = {pool.submit(rebuild_one, shot, rv, order.get(shot["id"], 0), examples, teaching): shot["id"]
                       for shot, rv in todo}  # fmt: skip
            for fut in as_completed(futures):
                try:
                    f.write(json.dumps(fut.result()) + "\n")
                    f.flush()
                except Exception as err:
                    print(f"{futures[fut]}: ERROR {type(err).__name__}: {str(err)[:160]}", flush=True)


if __name__ == "__main__":
    main()
