"""Build Halo SFT, preference, and offline GRPO files from selected rows.

    python -m worlds.data.build_files sft --selected selected.jsonl --style P --out files/
    python -m worlds.data.build_files pairs --selected selected.jsonl --failed mini-failed.jsonl --out files/
    python -m worlds.data.build_files groups --samples samples.jsonl --out files/
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from pipeline.csv_rebuild.pick_and_pairs import is_claude
from worlds.data.blocklist import scan
from worlds.items.format import SHAPES, check_item_voxels, parse_item
from worlds.items.guide import build_item_guide, build_item_request
from worlds.items.voxels import voxelize

JUDGE_TEXT_KEYS = {"problems", "looks_like", "fixes", "critique", "feedback"}
REJECT_CODES = {"bad_number", "out_of_grid", "floating_part", "bad_value", "unknown_block",
                "bad_type", "unknown_field", "wrong_grid"}


def read_jsonl(path: Path) -> list[dict]:
    """Read nonempty JSONL lines."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def guard(row: dict) -> None:
    """Refuse judge words and Claude critics before reading any row content."""
    def keys(value: object) -> set[str]:
        if isinstance(value, dict):
            return set(value) | set().union(*(keys(v) for v in value.values()))
        if isinstance(value, list):
            return set().union(*(keys(v) for v in value))
        return set()

    if keys(row) & JUDGE_TEXT_KEYS:
        raise SystemExit(2)
    critic = row.get("critic") or {"model": row.get("critic_model") or ""}
    if is_claude(critic):
        raise SystemExit(2)
    if row.get("split") == "train" and not row.get("teacher_model"):
        raise SystemExit(2)


def lay_out(item: dict) -> str:
    """Lay out one item without altering a value or a voxel."""
    head = {key: item[key] for key in ("version", "grid", "name") if key in item}
    lines = [json.dumps(head)[:-1] + ', "commands": [']
    for index, command in enumerate(item["commands"]):
        ordered = {key: command[key] for key in ("part", *SHAPES, "block", "hollow") if key in command}
        lines.append(json.dumps(ordered) + ("," if index + 1 < len(item["commands"]) else ""))
    lines.append("]}")
    output = "\n".join(lines)
    parsed, issues = parse_item(output)
    original_voxels = check_item_voxels(item)[1]
    laid_voxels = check_item_voxels(parsed)[1] if parsed is not None else None
    original_cells = original_voxels.cells if original_voxels else voxelize(item).cells
    laid_cells = laid_voxels.cells if laid_voxels else voxelize(parsed).cells
    if issues or parsed is None or laid_cells != original_cells:
        raise ValueError("item layout changed voxels or did not parse")
    return output


def parts(row: dict) -> str:
    """Use the maker's saved Parts text, adding only its required prefix."""
    value = row.get("parts_line") or ""
    return value if value.startswith("Parts:") else "Parts: " + value


def messages(row: dict, assistant_only_reasoning: bool = False) -> list[dict]:
    """Build the shared item request from the guide and saved prompt."""
    result = [{"role": "system", "content": build_item_guide()},
              {"role": "user", "content": build_item_request(row["prompt_text"], row["grid"])}]
    if not assistant_only_reasoning:
        for message in result:
            message["reasoning_content"] = None
    return result


def assistant(row: dict, style: str) -> dict:
    """Build a P or M style reply from the maker's saved text."""
    item_text = lay_out(row["item"])
    if style == "M" and row.get("set") == "mini":
        return {"role": "assistant", "reasoning_content": row.get("maker_thinking") or "",
                "content": parts(row) + "\n" + item_text}
    return {"role": "assistant", "reasoning_content": parts(row), "content": item_text}


def metadata(row: dict) -> dict:
    """Copy only flat non-text-judge metadata that Halo may load."""
    return {key: row.get(key) for key in (
        "row_id", "teacher_provider", "teacher_model", "teacher_route", "prompt_style", "noun", "judge_score"
    )}


def checked(output: dict) -> dict:
    """Refuse a held-out word anywhere in a written training line."""
    if scan(output):
        raise ValueError(f"held-out word in {output.get('row_id')}")
    return output


def write_files(name: str, rows: list[dict], out: Path, test_n: int, extra_report: dict | None = None) -> None:
    """Write train and a seeded placeholder copy for Halo's required test split."""
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    test = rng.sample(rows, min(test_n, len(rows)))
    for split, values in (("train", rows), ("test", test)):
        (out / f"{name}-{split}.jsonl").write_text("".join(json.dumps(checked(row)) + "\n" for row in values))
    report = {"train": len(rows), "test": len(test),
              "makers": dict(Counter(r.get("teacher_model") or r.get("chosen_model") for r in rows)),
              "token_sums": {key: sum(r.get(key) or 0 for r in rows) for key in ("tok_prompt", "tok_thinking", "tok_answer")}}
    report.update(extra_report or {})
    (out / "build-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))  # noqa: T201


def build_sft(args) -> None:
    """Write selected item and optional replay rows."""
    allowed = set(args.only_prompts.read_text().splitlines()) if args.only_prompts else None
    rows = []
    token_sums = Counter()
    for row in read_jsonl(args.selected):
        guard(row)
        if row.get("split") != "train" or (allowed is not None and row["prompt_id"] not in allowed):
            continue
        if args.style == "M" and row.get("set") == "mini" and (row.get("tok_thinking") or 0) > args.mini_max_tokens:
            continue
        output = {**metadata(row), "prompt": [*messages(row, args.assistant_only_reasoning), assistant(row, args.style)]}
        rows.append(checked(output))
        token_sums.update({key: row.get(key) or 0 for key in ("tok_prompt", "tok_thinking", "tok_answer")})
        if args.limit and len(rows) >= args.limit:
            break
    if args.replay and not args.limit:
        for row in read_jsonl(args.replay):
            guard(row)
            rows.append(checked(row))
    if args.reasoning_effort is not None:
        for row in rows:
            row["reasoning_effort"] = args.reasoning_effort
    write_files("sft", rows, args.out, 100,
                {"styles": {args.style: len(rows)}, "token_sums": dict(token_sums)})


def build_pairs(args) -> None:
    """Pair kept teachers with parseable failed Mini tries of the same prompt."""
    selected = defaultdict(list)
    for row in read_jsonl(args.selected):
        guard(row)
        if (row.get("split") == "train" and row.get("use") == "sft" and
                (row.get("judge_score") or 0) >= 4 and (row.get("tok_prompt") or 0) <= 2000 and
                (row.get("tok_answer") or 0) <= 2000):
            selected[row["prompt_id"]].append(row)
    failed = defaultdict(list)
    for row in read_jsonl(args.failed):
        guard(row)
        if (row.get("fail_code") in REJECT_CODES and row.get("reply_text") and
                len(row["reply_text"]) / 2.5 <= 2000):
            failed[row["id"]].append(row)
    pairs = []
    for prompt_id, chosen_rows in selected.items():
        chosen = max(chosen_rows, key=lambda r: (r.get("judge_score") or 0, r.get("structure") or 0))
        used_codes = set()
        for rejected in sorted(failed[prompt_id], key=lambda r: r.get("fail_code") in used_codes):
            if len(used_codes) >= 2:
                break
            code = rejected["fail_code"]
            if code in used_codes:
                continue
            reply = rejected["reply_text"]
            brace = reply.find("{")
            if brace < 0:
                continue
            item, _ = parse_item(reply[brace:])
            if item is None:
                continue
            try:
                rejected_text = lay_out(item)
            except (ValueError, TypeError, AttributeError):
                continue
            before = reply[:brace].strip()
            rejected_message = {"role": "assistant", "reasoning_content": before,
                                "content": rejected_text}
            output = {"row_id": f"pair:{chosen['row_id']}:{rejected['run']}:{rejected['round']}",
                      "chosen_model": chosen["teacher_model"], "rejected_model": "thinkingmachines/Inkling-2-Mini",
                      "fail_code": code, "prompt": messages(chosen, args.assistant_only_reasoning),
                      "chosen": [assistant(chosen, "P")], "rejected": [rejected_message]}
            pairs.append(checked(output))
            used_codes.add(code)
            if args.limit and len(pairs) >= args.limit:
                break
        if args.limit and len(pairs) >= args.limit:
            break
    write_files("pairs", pairs, args.out, 20)


def build_groups(args) -> None:
    """Group graded samples and apply the step 10 reward formula."""
    grouped = defaultdict(list)
    for row in read_jsonl(args.samples):
        guard(row)
        grouped[row["id"]].append(row)
    rows = []
    for prompt_id, samples in grouped.items():
        rewards, completions = [], []
        for sample in samples:
            grade = sample["grade"]
            length = min(1.0, max(0.5, 1 - 0.5 * (sample.get("output_tokens", 0) - 1500) / 2500))
            rewards.append(round((grade["gate"] * (0.6 + 0.4 * grade["composite_structure"]) * length) / 0.05) * 0.05)
            output = sample["output"]
            brace = output.find("{")
            thinking = sample.get("thinking") if sample.get("thinking") is not None else output[:brace].strip() if brace >= 0 else ""
            content = output[brace:] if brace >= 0 else output
            completions.append([{"role": "assistant", "reasoning_content": thinking, "content": content}])
        if len(set(rewards)) > 1:
            rows.append(checked({"row_id": f"grpo:{prompt_id}", "prompt": messages({"prompt_text": samples[0]["text"], "grid": samples[0]["grid"]}),
                                 "completions": completions, "rewards": rewards}))
    write_files("groups", rows, args.out, 0)


def main() -> None:
    """Dispatch the requested Halo file build."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sft = sub.add_parser("sft")
    sft.add_argument("--selected", type=Path, required=True)
    sft.add_argument("--style", choices=("P", "M"), required=True)
    sft.add_argument("--replay", type=Path)
    sft.add_argument("--only-prompts", type=Path)
    sft.add_argument("--mini-max-tokens", type=int, default=5000)
    sft.add_argument("--limit", type=int)
    sft.add_argument("--name")
    sft.add_argument("--assistant-only-reasoning", action="store_true")
    sft.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high"))
    sft.add_argument("--out", type=Path, required=True)
    pairs = sub.add_parser("pairs")
    pairs.add_argument("--selected", type=Path, required=True)
    pairs.add_argument("--failed", type=Path, required=True)
    pairs.add_argument("--limit", type=int)
    pairs.add_argument("--assistant-only-reasoning", action="store_true")
    pairs.add_argument("--out", type=Path, required=True)
    groups = sub.add_parser("groups")
    groups.add_argument("--samples", type=Path, required=True)
    groups.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"sft": build_sft, "pairs": build_pairs, "groups": build_groups}[args.command](args)


if __name__ == "__main__":
    main()
