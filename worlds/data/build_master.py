"""Organize every saved item candidate into the provenance-first master table.

    python -m worlds.data.build_master --runs ../runs --out ../runs/training-data-plan/data/master.jsonl
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from pipeline.csv_rebuild.pick_and_pairs import is_claude
from worlds.data.blocklist import find_held_out
from worlds.items.checks import grade_item, resolve_failure
from worlds.items.voxels import voxelize

JUDGE_TEXT_KEYS = {"problems", "looks_like", "fixes", "note"}
CSV_KEYS = {"mistral-1": "m1", "mistral-2": "m2", "mistral-3": "m3", "mistral-4": "m4",
            "meta-1": "muse", "luna-1a": "luna", "luna-1b": "luna", "luna-1c": "luna",
            "luna-2": "luna", "fix-codex": "codex", "fix-meta": "muse",
            "fix-mistral": "mistral", "fix-vibe": "vibe"}
PROBE_VERDICT_ALIASES = {
    "luna": "codex-luna",
    "glm": "glm-5.4",
    "sol": "codex",
    "muse": "meta",
    "qwenmax": "qwen4-max",
    "small": "inkling-small",
    "deepseek": "deepseek-v4-pro",
    "qwen27": "qwen3.8-27b",
}


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file if it exists."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _keys(value: object) -> set[str]:
    """Collect JSON keys to reject candidate rows carrying judge prose."""
    if isinstance(value, dict):
        return set(value) | set().union(*(_keys(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(_keys(v) for v in value))
    return set()


def judge_scores(
    paths: list[Path], *, aliases: dict[str, str] | None = None
) -> dict[tuple[str, str], tuple[int, str]]:
    """Join scores by prompt id and normalized candidate key; later files win."""
    aliases = aliases or {}
    scores = {}
    for path in sorted(paths):
        for row in read_jsonl(path):
            judge = (row.get("judge") or {}).get("model")
            for key, verdict in (row.get("verdicts") or {}).items():
                score = verdict.get("score")
                if score is not None:
                    scores[(row["id"], aliases.get(key, key))] = score, judge
    return scores


def _held_out_fields(prompt: dict, item: dict | None, parts: str, thinking: str) -> list[dict]:
    """Scan the prompt and every maker-authored item field that can name a noun."""
    fields = {"prompt_text": prompt.get("text", ""), "item.name": (item or {}).get("name", ""),
              "parts_line": parts, "maker_thinking": thinking}
    for index, command in enumerate((item or {}).get("commands") or []):
        fields[f"item.commands[{index}].part"] = command.get("part", "")
    return [{"word": word, "field": field} for field, value in fields.items() if isinstance(value, str)
            for word in find_held_out(value)]


def _example_copy(item: dict | None, examples: list[dict]) -> float:
    """Return the largest occupied-cell IoU with an example on the same grid."""
    if not item:
        return 0.0
    cells = set(voxelize(item).cells)
    if not cells:
        return 0.0
    return max((len(cells & other) / len(cells | other) for example, other in examples
                if example["grid"] == item.get("grid") and cells | other), default=0.0)


def build(runs: Path, *, gen_judge_path: Path | None = None) -> tuple[list[dict], Counter]:
    """Read all present source families and produce unique organizer rows."""
    examples_dir = Path(__file__).resolve().parents[1] / "items/examples"
    examples = [(item, set(voxelize(item).cells)) for path in examples_dir.glob("*.json")
                if (item := json.loads(path.read_text()))]
    csv_judge = judge_scores(list((runs / "csv-rebuild").glob("judge-opus*.jsonl")))
    gen_root = runs / "gen-rebuild"
    gen_judge = judge_scores(list(gen_root.glob("judge-opus*.jsonl")))
    if gen_judge_path is not None and not gen_judge_path.is_file():
        raise FileNotFoundError(gen_judge_path)
    gen_judge.update(judge_scores([gen_judge_path or gen_root / "judge-sol-62.jsonl"]))
    probe_judge = judge_scores(
        [path for path in (runs / "item-probe/judge").glob("*.jsonl") if not path.name.startswith(".")],
        aliases=PROBE_VERDICT_ALIASES,
    )
    reviews = {row["id"]: row.get("scores") or {} for row in read_jsonl(runs / "csv-mini2/review.jsonl")}
    sources = []
    sources += [("csv", p, p.parent.name)
                for p in sorted((runs / "csv-rebuild/cand").glob("*/rows.jsonl"))]
    sources += [("probe", p, p.parent.name)
                for p in sorted((runs / "item-probe").glob("*/rows.jsonl"))]
    sources += [("mini", p, p.parent.name)
                for p in sorted((runs / "csv-mini2").glob("one-shot-*/rows.jsonl"))]
    sources += [("mini", runs / "csv-mini2/rebuild.jsonl", "rebuild")]
    sources += [("gen", p, p.parent.name)
                for p in sorted((runs / "gen-rebuild/cand").glob("*/rows.jsonl"))]
    sources += [("ext", runs / "training-data-plan/data/ext/rows.jsonl", "external")]
    output, counts, ids = [], Counter(), set()
    for family, path, candidate in sources:
        if not path.exists():
            continue
        for line_number, raw in enumerate(read_jsonl(path), 1):
            # Rebuild rows carry Sol's old review object; project maker fields without reading its words.
            row = {key: raw.get(key) for key in ("id", "prompt", "notes", "thinking", "item", "teacher",
                                                  "critic", "comparison_only", "tokens", "source", "license",
                                                  "prompt_text", "grid", "airborne", "teacher_model", "teacher_provider")}
            if family == "ext":
                row["prompt_credit"] = raw.get("prompt_credit")
            if family != "ext" and _keys({k: v for k, v in raw.items() if k != "review"}) & JUDGE_TEXT_KEYS:
                raise ValueError(f"judge-text key in {path}:{line_number}")
            prompt = row.get("prompt") or {}
            if family == "ext":
                prompt = {"id": row["id"], "text": row.get("prompt_text"),
                          "grid": row.get("grid") or (row.get("item") or {}).get("grid"),
                          "airborne": row.get("airborne")}
            teacher = row.get("teacher") or {"provider": row.get("teacher_provider"), "model": row.get("teacher_model")}
            if is_claude(row.get("critic")):
                raise SystemExit(2)
            model = teacher.get("model")
            comparison = family == "probe" and candidate == "gen3d-blip3d"
            if comparison and "trellis" not in str(model).lower() and "gen3d" not in candidate:
                raise ValueError(f"comparison-only row not TRELLIS/gen3d: {path}:{line_number}")
            if not comparison and not model:
                raise ValueError(f"trainable row lacks teacher_model: {path}:{line_number}")
            item = row.get("item")
            score, judge_model = (None, None)
            if family == "csv":
                score, judge_model = csv_judge.get((row["id"], CSV_KEYS.get(candidate, candidate)), (None, None))
            elif family == "gen":
                score, judge_model = gen_judge.get((row["id"], candidate), (None, None))
            elif family == "probe":
                score, judge_model = probe_judge.get((row["id"], candidate), (None, None))
            elif family == "mini" and candidate.startswith("one-shot"):
                run = "run-" + candidate.rsplit("-", 1)[-1]
                score = reviews.get(row["id"], {}).get(run)
                judge_model = "gpt-6-sol" if score is not None else None
            grade = grade_item(item, prompt) if item else None
            route = teacher.get("provider") or ""
            route = "api" if route in ("vibe", "codex", "mistral", "meta") else "modal" if route == "modal-inkling" else route
            style = ("terrain" if prompt.get("category") in ("terrain", "terrain_item") else
                     "csv_noun_short" if str(prompt.get("id", "")).startswith("noun-") else
                     "csv_long" if str(prompt.get("id", "")).startswith("csv-") else "generator")
            actual_family = "csvnoun" if family == "gen" and style == "csv_noun_short" else family
            row_id = f"{actual_family}:{row['id']}:{candidate}"
            if row_id in ids:
                raise ValueError(f"duplicate row_id {row_id}")
            ids.add(row_id)
            master = {"row_id": row_id, "set": actual_family, "source_file": str(path), "source_line": line_number,
                      "prompt_id": prompt.get("id"), "prompt_text": prompt.get("text"), "grid": prompt.get("grid"),
                      "airborne": prompt.get("airborne"), "prompt_style": style, "noun": prompt.get("noun"),
                      "category": prompt.get("category"), "shape": prompt.get("shape"),
                      "symmetric": prompt.get("symmetric"), "colour_family": prompt.get("colour_family"),
                      "prompt_credit": row.get("prompt_credit") or ("generator code" if style == "generator" else
                        "generator code from a CSV noun named by mistral-large-4-0" if style == "csv_noun_short" else
                        "the lead's own CSV dataset, prompts by the lead and non-Claude models"),
                      "item": item, "reply_text": None, "parts_line": row.get("notes") or "",
                      "maker_thinking": row.get("thinking") or "", "n_commands": len(item.get("commands") or []) if item else 0,
                      "teacher_provider": teacher.get("provider"), "teacher_model": model, "teacher_route": route,
                      "critic_model": (row.get("critic") or {}).get("model"), "comparison_only": comparison,
                      "valid": grade["gate"] if grade else False,
                      "fail_code": resolve_failure(grade, json.dumps(item)) if grade else "empty",
                      "structure": grade["composite_structure"] if grade and score is not None else None,
                      "warnings": grade["warnings"] if grade else None, "judge_model": judge_model,
                      "judge_score": score, "judge_picture": "level0" if family == "csv" else "level3" if score is not None else None,
                      "tok_prompt": None, "tok_thinking": None, "tok_answer": None,
                      "held_out_hit": _held_out_fields(prompt, item, row.get("notes") or "", row.get("thinking") or ""),
                      "example_copy": _example_copy(item, examples), "flags": prompt.get("flags") or [],
                      "split": None, "use": None, "exclude_reason": None}
            if family == "ext":
                master.update(source_file=row.get("source"), source=row.get("source"),
                              license=row.get("license"), prompt_credit=row.get("prompt_credit"))
            output.append(master)
            counts[str(path)] += 1
    failed_path = runs / "training-data-plan/data/mini-failed.jsonl"
    for line_number, row in enumerate(read_jsonl(failed_path), 1):
        prompt = row.get("prompt") or {}
        if is_claude(row.get("critic")):
            raise SystemExit(2)
        row_id = f"mini_failed:{row.get('id')}:{row.get('run')}:{row.get('round')}"
        if row_id in ids:
            raise ValueError(f"duplicate row_id {row_id}")
        ids.add(row_id)
        output.append({"row_id": row_id, "set": "mini_failed", "source_file": str(row.get("source_file") or failed_path),
                       "source_line": row.get("source_line") or line_number, "prompt_id": row.get("id"),
                       "prompt_text": prompt.get("text"), "grid": prompt.get("grid"), "airborne": prompt.get("airborne"),
                       "prompt_style": "csv_long", "noun": None, "category": None, "shape": None,
                       "symmetric": None, "colour_family": None,
                       "prompt_credit": "the lead's own CSV dataset, prompts by the lead and non-Claude models",
                       "item": None, "reply_text": row.get("reply_text"), "parts_line": "", "maker_thinking": "",
                       "n_commands": 0, "teacher_provider": "modal-inkling", "teacher_model": "thinkingmachines/Inkling-2-Mini",
                       "teacher_route": "modal", "critic_model": None, "comparison_only": False, "valid": False,
                       "fail_code": row.get("fail_code"), "structure": None, "warnings": None, "judge_model": None,
                       "judge_score": None, "judge_picture": None, "tok_prompt": None, "tok_thinking": None,
                       "tok_answer": None, "held_out_hit": _held_out_fields(prompt, None, "", ""),
                       "example_copy": 0.0, "flags": [], "split": None, "use": None, "exclude_reason": None})
        counts[str(failed_path)] += 1
    replay_path = runs / "training-data-plan/data/replay.jsonl"
    for line_number, row in enumerate(read_jsonl(replay_path), 1):
        if is_claude(row.get("critic")):
            raise SystemExit(2)
        prompt = row.get("prompt") or []
        text = prompt[0].get("content", "") if prompt else ""
        row_id = row["row_id"]
        if row_id in ids:
            raise ValueError(f"duplicate row_id {row_id}")
        ids.add(row_id)
        output.append({"row_id": row_id, "set": "replay", "source_file": str(replay_path),
                       "source_line": line_number, "prompt_id": row_id, "prompt_text": text,
                       "grid": None, "airborne": None, "prompt_style": "replay", "noun": None,
                       "category": None, "shape": None, "symmetric": None, "colour_family": None,
                       "prompt_credit": "HuggingFaceH4/ultrachat_200k MIT", "item": None,
                       "reply_text": prompt[-1].get("content") if prompt else None, "parts_line": "",
                       "maker_thinking": prompt[-1].get("reasoning_content") if prompt else "",
                       "n_commands": 0, "teacher_provider": "modal-inkling", "teacher_model": row["teacher_model"],
                       "teacher_route": "modal", "critic_model": None, "comparison_only": False,
                       "valid": True, "fail_code": None, "structure": None, "warnings": None,
                       "judge_model": None, "judge_score": None, "judge_picture": None,
                       "tok_prompt": None, "tok_thinking": None, "tok_answer": None,
                       "held_out_hit": _held_out_fields({"text": text}, None, "", prompt[-1].get("reasoning_content") if prompt else ""),
                       "example_copy": 0.0, "flags": [], "split": None, "use": None, "exclude_reason": None})
        counts[str(replay_path)] += 1
    return output, counts


def main() -> None:
    """Write the master table and per-file counts."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gen-judge", type=Path, help="override the generated cohort Codex judge path")
    args = parser.parse_args()
    rows, counts = build(args.runs, gen_judge_path=args.gen_judge)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(json.dumps({"rows": len(rows), "by_source_file": counts, "by_set": Counter(r["set"] for r in rows)}, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
