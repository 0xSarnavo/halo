"""First tries through Mistral's batch API (half price): the same request item_teach sends, no checker repairs.

  submit   builds one request per (candidate, prompt) with item_teach.build_messages (examples rotate with the
           prompt's position in its file, as in item_teach), uploads them as one file and starts one job.
  collect  waits for the job, checks every reply with the item checker and writes rows shaped like item_teach's
           to <cand-root>/<key>/rows.jsonl (ids already there are skipped). A reply that fails the checker is
           kept as a failed row (item null, the checker's issues and the reply), not repaired: run item_teach
           --retry-failed live on the prompts that need more valid items.

Run from the repo root:
  uv run -q --no-project --python 3.12 --with numpy python -m pipeline.csv_rebuild.mistral_batch submit \
      --job-dir $ITEMS_DATA/csv-rebuild/batch/pilot --cand mistral-1=$ITEMS_DATA/csv-rebuild/waves/pilot.c1.jsonl ... --env-file .env
  ... python -m pipeline.csv_rebuild.mistral_batch collect --job-dir $ITEMS_DATA/csv-rebuild/batch/pilot --cand-root $ITEMS_DATA/csv-rebuild/cand --wait --env-file .env
"""

import argparse
import json
import os
import sys
import time
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path

from worlds.format.schema import format_issues, has_errors
from worlds.gen.item_teach import (
    EMPTY_REPLY,
    MAKER_MODELS,
    TEACHER_MAX_TOKENS,
    _as_dict,
    build_messages,
    load_examples,
)
from worlds.gen.teach import TEMPERATURE, _text, _thinking, read_env_file
from worlds.items.checks import grade_item
from worlds.items.format import check_item_voxels, parse_item

API = "https://api.mistral.ai/v1"
DONE = ("SUCCESS", "FAILED", "TIMEOUT_EXCEEDED", "CANCELLED")


def call(method: str, path: str, body: bytes | None = None, content_type: str = "application/json") -> bytes:
    headers = {"Authorization": f"Bearer {os.environ['MISTRAL_API_KEY']}", "Content-Type": content_type}
    request = urllib.request.Request(API + path, data=body, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def submit(args: argparse.Namespace) -> None:
    examples = load_examples()
    lines, prompts = [], {}
    for key, path in (c.split("=", 1) for c in args.cand):
        for index, prompt in enumerate(read_jsonl(Path(path))):
            body = {"messages": build_messages(prompt, examples, index), "max_tokens": TEACHER_MAX_TOKENS,
                    "temperature": TEMPERATURE}  # fmt: skip
            lines.append(json.dumps({"custom_id": f"{key}|{prompt['id']}", "body": body}))
            prompts[f"{key}|{prompt['id']}"] = prompt
    boundary = uuid.uuid4().hex
    form = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"file\"; filename=\"requests.jsonl\"\r\n"
            f"Content-Type: application/jsonl\r\n\r\n").encode() + "\n".join(lines).encode() + f"\r\n--{boundary}--\r\n".encode()  # fmt: skip
    uploaded = json.loads(call("POST", "/files", form, f"multipart/form-data; boundary={boundary}"))
    job = {"input_files": [uploaded["id"]], "model": args.model, "endpoint": "/v1/chat/completions"}
    job = json.loads(call("POST", "/batch/jobs", json.dumps(job).encode()))
    args.job_dir.mkdir(parents=True, exist_ok=True)
    (args.job_dir / "job.json").write_text(json.dumps({**job, "submitted_at": datetime.now(UTC).isoformat()}, indent=1))
    (args.job_dir / "prompts.json").write_text(json.dumps(prompts))
    sys.stdout.write(f"job {job['id']}: {len(lines)} requests, {job['status']}\n")


def to_row(prompt: dict, model: str, job_id: str, result: dict) -> dict:
    """An item_teach-shaped row (critiques 0, one round, no repairs) from one batch result."""
    body = (result.get("response") or {}).get("body") or {}
    message = ((body.get("choices") or [{}])[0]).get("message") or {}
    usage = body.get("usage") or {}
    reply, thinking = _text(message.get("content")), _thinking(message)
    tokens = {"input": usage.get("prompt_tokens", 0), "output": usage.get("completion_tokens", 0)}
    item, issues = (parse_item(reply) if reply.strip() else (None, None))
    if item is not None and not issues:
        issues, voxels = check_item_voxels(item, prompt.get("airborne"), prompt.get("grid"))
    passed = item is not None and issues is not None and not has_errors(issues)
    issues_text = format_issues(issues) if issues else (EMPTY_REPLY if not reply.strip() else str(result.get("error") or ""))
    round_row = {"item": item if passed else None, "issues": issues_text, "critic": None, "tokens": tokens,
                 "scores": _as_dict(grade_item(reply, prompt)) if passed else None, "thinking": thinking if passed else "",
                 "notes": reply[: reply.find("{")].strip().removesuffix("```json").strip() if passed else ""}  # fmt: skip
    if not passed:
        round_row["reply"] = reply[-2000:]
    return {"id": prompt["id"], "prompt": prompt, "notes": round_row["notes"], "thinking": round_row["thinking"],
            "item": round_row["item"], "teacher": {"provider": "mistral", "model": model, "reasoning_effort": None},
            "comparison_only": False, "reference": None, "critic": None, "rounds": [round_row],
            "best_round": 1 if passed else None, "scores": round_row["scores"], "tokens": tokens,
            "batch": {"job": job_id, "first_try_only": True}}  # fmt: skip


def collect(args: argparse.Namespace) -> None:
    saved = json.loads((args.job_dir / "job.json").read_text())
    while True:
        job = json.loads(call("GET", f"/batch/jobs/{saved['id']}"))
        sys.stdout.write(f"{datetime.now(UTC):%H:%M:%S} {job['status']}: {job.get('succeeded_requests')} ok, "
                         f"{job.get('failed_requests')} failed of {job.get('total_requests')}\n")  # fmt: skip
        sys.stdout.flush()
        if job["status"] in DONE or not args.wait:
            break
        time.sleep(60)
    (args.job_dir / "job.json").write_text(json.dumps({**job, "submitted_at": saved["submitted_at"]}, indent=1))
    if job["status"] not in DONE or not job.get("output_file"):
        return
    prompts = json.loads((args.job_dir / "prompts.json").read_text())
    results = [json.loads(line) for line in call("GET", f"/files/{job['output_file']}/content").decode().splitlines() if line.strip()]
    (args.job_dir / "output.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    by_key: dict[str, list[dict]] = {}
    for result in results:
        key, _ = result["custom_id"].split("|", 1)
        by_key.setdefault(key, []).append(to_row(prompts[result["custom_id"]], job["model"], job["id"], result))
    for key, rows in by_key.items():
        folder = args.cand_root / key
        folder.mkdir(parents=True, exist_ok=True)
        done = {r["id"] for r in read_jsonl(folder / "rows.jsonl")}
        with (folder / "rows.jsonl").open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows if r["id"] not in done)
        sys.stdout.write(f"{key}: {sum(r['item'] is not None for r in rows)} of {len(rows)} passed the checker\n")
    missing = set(prompts) - {r["custom_id"] for r in results}
    if missing:
        sys.stdout.write(f"{len(missing)} requests have no result (see the job's error_file)\n")
    took = (job.get("completed_at") or 0) - (job.get("created_at") or 0)
    sys.stdout.write(f"turnaround {took / 60:.1f} min (created to completed)\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("submit", "collect"))
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--cand", action="append", default=[], help="submit: key=prompts.jsonl; repeat")
    parser.add_argument("--cand-root", type=Path, help="collect: rows go to <cand-root>/<key>/rows.jsonl")
    parser.add_argument("--model", default=MAKER_MODELS["mistral"])
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    if args.env_file:
        read_env_file(args.env_file)
    submit(args) if args.action == "submit" else collect(args)


if __name__ == "__main__":
    main()
