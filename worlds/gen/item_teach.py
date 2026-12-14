"""The see-and-fix teacher loop for item.v1: write an item, repair it with the checker, render it, let a vision
critic name what is wrong, revise, and keep the best round. `--critiques 0` skips the critic: checker repairs only.

Writes one row per prompt to <out>/rows.jsonl and the critic's picture of every round as <id>.r<k>.png; ids
already in rows.jsonl are skipped. Keys come from the environment (or `--env-file`):

    python -m worlds.gen.item_teach --seed 1 --n 40 --out runs/items-t1 --provider mistral --env-file .env

Makers: API providers (mistral, meta, openrouter) and the subscriptions (codex, claude), all through the same
checker repairs. Claude's items are comparison only: never training or distillation data (Anthropic's safeguards
blocked Claude-made training rows on Dec 5). They are marked `comparison_only` and go to a folder of their own.
"""

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

from worlds.format.schema import format_issues, has_errors
from worlds.gen import subs
from worlds.gen.item_prompts import generate_item_prompts
from worlds.gen.teach import PROVIDERS, Reply, chat, chat_reply, read_env_file
from worlds.items.checks import grade_item, resolve_failure
from worlds.items.format import check_item_voxels, parse_item
from worlds.items.guide import EXAMPLES_DIR, GUIDE_EXAMPLE, build_item_guide, build_item_request
from worlds.items.lowpoly import build_lowpoly
from worlds.items.render import render_sheet

CRITIC_MODEL = "thinkingmachines/inkling-2-small"
CRITIC_MAX_TOKENS = 8000
CRITIC_REASONING = "low"
CRITIC_TEMPERATURE = 0.0
TEACHER_MAX_TOKENS = 16000
EXAMPLES_PER_PROMPT = 3
REPAIRS = 2
CRITIQUES = 3
STALL_ROUNDS = 2
GOOD_SCORE = 4
BLOCKING_PROBLEMS = ("missing", "detached")
CRITIC_TEXT = (
    "This low-poly model should be: '{prompt}'. Views: front-right, back-left, side, top. Reply as JSON: "
    "looks_like (3 words), problems (up to 3, most important first: missing part, wrong proportion, wrong colour, "
    "detached part, wrong place; say where), score 1-5."
)
REVISE_TEXT = "Change only what is needed; write the whole item again."
PARTS_TEXT = "Before the JSON, write one line listing the parts."
EMPTY_REPLY = "the model returned no answer text"
SUBSCRIPTIONS = {"codex": subs.run_codex, "claude": subs.run_claude, "vibe": subs.run_vibe}
MAKER_MODELS = {
    "mistral": "mistral-large-4-0",
    "meta": "muse-spark-1.3",
    "codex": "gpt-6-sol",
    "claude": "claude-opus-5-5",
    "vibe": "mistral-large-4-0",
}
COMPARISON_ONLY_MAKERS = ("claude",)
COMPARISON_MARKER = "COMPARISON_ONLY.txt"
COMPARISON_NOTE = "This item is for a comparison only and will not be used as training data."
REFERENCE_TEXT = (
    "A reference picture of the item is attached: build the item to match it (parts, proportions, colours)."
)
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# Calls at once per subscription tool in one process (SUBS_<TOOL>_PARALLEL); the guard's ledger assumes few.
_SUB_LOCKS = {tool: threading.BoundedSemaphore(int(os.environ.get(f"SUBS_{tool.upper()}_PARALLEL", "1")))
              for tool in SUBSCRIPTIONS}  # fmt: skip
_SCORE = re.compile(r"\s*(\d+(?:\.\d+)?)\s*(?:/\s*5)?\s*")
_DECODER = json.JSONDecoder()


@dataclass(frozen=True)
class Teaching:
    """Who writes and who critiques, and the loop's budgets."""

    provider: str
    model: str
    critic_provider: str
    critic_model: str
    out: Path
    repairs: int = REPAIRS
    critiques: int = CRITIQUES
    reasoning: str | None = None
    max_tokens: int = TEACHER_MAX_TOKENS
    references: Path | None = None  # a folder of <prompt id>.png pictures the maker builds to match

    @property
    def comparison_only(self) -> bool:
        return self.provider in COMPARISON_ONLY_MAKERS


@dataclass
class _Attempt:
    """One teacher round after its checker repairs: the item (None if it never passed) and what it cost."""

    item: dict | None
    voxels: object
    reply: str
    issues: str
    input_tokens: int
    output_tokens: int
    thinking: str = ""
    backends: tuple[str, ...] = ()  # the backends that answered this round's calls (provider `inkling`)


def load_examples() -> list[tuple[str, dict]]:
    """(prompt, item) pairs from the examples folder, minus the guide's own example.

    A file holds either {"prompt", "item"} or a bare item, whose name (or file name) stands in for the prompt.
    """
    examples = []
    for path in sorted(EXAMPLES_DIR.glob("*.json")):
        if path.name == GUIDE_EXAMPLE:
            continue
        data = json.loads(path.read_text())
        if "item" in data:
            examples.append((data["prompt"], data["item"]))
        else:
            examples.append((data.get("name") or path.stem.replace("_", " "), data))
    return examples


def _parts_line(item: dict) -> str:
    parts = list(dict.fromkeys(c["part"] for c in item["commands"] if c.get("part")))
    return "Parts: " + (", ".join(parts) if parts else item.get("name", "one body"))


def build_messages(prompt: dict, examples: list[tuple[str, dict]], index: int, picture: bool = False) -> list[dict]:
    """The system text (format guide and three examples, rotating with `index`) and the request, with the prompt's
    `hint` (if any) after it."""
    picked = [examples[(index + k) % len(examples)] for k in range(min(EXAMPLES_PER_PROMPT, len(examples)))]
    shown = "\n\n".join(
        f"Prompt: {text}\n{_parts_line(item)}\n{json.dumps(item, separators=(',', ':'))}" for text, item in picked
    )
    system = "You build single 3D items as shape commands on a voxel grid, in the format below.\n\n"
    system += build_item_guide() + (f"\n\nExamples:\n\n{shown}" if shown else "")
    hint = (
        f"\n{prompt['hint']}" if prompt.get("hint") else ""
    )  # teacher-only guidance; training rows keep the plain request
    reference = f"\n{REFERENCE_TEXT}" if picture else ""
    ask = f"{build_item_request(prompt['text'], prompt['grid'])}{hint}{reference}\n{PARTS_TEXT}"
    return [{"role": "system", "content": system}, {"role": "user", "content": ask}]


def _flatten(messages: list[dict]) -> str:
    """One prompt for a subscription CLI: the system text, then each turn under its role."""
    return "\n\n".join(m["content"] if m["role"] == "system" else f"[{m['role']}]\n{m['content']}" for m in messages)


def _with_picture(messages: list[dict], picture: Path) -> list[dict]:
    """The messages with `picture` attached to the first user turn, as an OpenAI-style image part."""
    url = "data:image/png;base64," + base64.b64encode(picture.read_bytes()).decode()
    first = next(k for k, m in enumerate(messages) if m["role"] == "user")
    content = [{"type": "text", "text": messages[first]["content"]}, {"type": "image_url", "image_url": {"url": url}}]
    return [*messages[:first], {"role": "user", "content": content}, *messages[first + 1 :]]


def ask_maker(teaching: Teaching, messages: list[dict], picture: Path | None = None) -> Reply:
    """The maker's reply to `messages`, through its API or its subscription, with any thinking text it returns.

    Subscription calls run one at a time per tool (the guard's ledger and caps assume it), from an empty folder so
    no project instructions reach the maker. Comparison-only makers are told their item is not training data.
    Claude's thinking is never kept: its items are comparison only.
    """
    if teaching.provider not in SUBSCRIPTIONS:
        sent = _with_picture(messages, picture) if picture else messages
        return chat_reply(
            teaching.provider, teaching.model, sent, teaching.max_tokens, reasoning_effort=teaching.reasoning
        )
    run = SUBSCRIPTIONS[teaching.provider]
    extra = {}
    if picture:
        extra["images"] = [picture] if teaching.provider == "codex" else [picture.read_bytes()]
    if teaching.provider == "vibe":  # its own system prompt slot: our guide replaces Vibe's instructions
        extra["system"], messages = messages[0]["content"], messages[1:]
    with _SUB_LOCKS[teaching.provider], tempfile.TemporaryDirectory() as empty:
        prompt = _flatten(messages) + (f"\n\n{COMPARISON_NOTE}" if teaching.comparison_only else "")
        result = run(prompt, teaching.model, cwd=Path(empty), **extra)
    thinking = "" if teaching.comparison_only else result.thinking
    return Reply(result.text, result.input_tokens, result.output_tokens, thinking)


def _write_item(messages: list[dict], prompt: dict, teaching: Teaching, picture: Path | None = None) -> _Attempt:
    """Asks for an item on `messages` (extended in place) and repairs it with the checker's issues.

    An empty reply uses up one try and is not added to `messages`. A round that never passes leaves the last
    repair request (or the original request) at the end of `messages`, so the next round retries.
    """
    tokens_in = tokens_out = 0
    reply, issues_text, backends = "", "", []
    for _ in range(teaching.repairs + 1):
        answer = ask_maker(teaching, messages, picture)
        reply, thinking = answer.text, answer.thinking
        tokens_in, tokens_out = tokens_in + answer.input_tokens, tokens_out + answer.output_tokens
        if answer.backend:
            backends.append(answer.backend)
        if not reply.strip():
            # Ask again on the same messages: an empty assistant turn is refused (Mistral: HTTP 400).
            issues_text = EMPTY_REPLY
            continue
        messages.append({"role": "assistant", "content": reply})
        item, issues = parse_item(reply)
        voxels = None
        if not issues:
            issues, voxels = check_item_voxels(item, prompt.get("airborne"), prompt.get("grid"))
        if not has_errors(issues):
            return _Attempt(
                item, voxels, reply, format_issues(issues), tokens_in, tokens_out, thinking, tuple(backends)
            )
        issues_text = format_issues(issues)
        fix = f"The item has these problems:\n{issues_text}\nFix them and write the whole item again."
        messages.append({"role": "user", "content": fix})
    return _Attempt(None, None, reply, issues_text, tokens_in, tokens_out, backends=tuple(backends))


def _read_score(value: object) -> float | None:
    """A critic score as a number: 4, 4.5, "4" or "4/5"; None for anything else."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    match = _SCORE.fullmatch(value) if isinstance(value, str) else None
    return float(match.group(1)) if match else None


def _read_verdict(reply: str) -> dict:
    """The critic's JSON (looks_like, problems, score clamped to 1-5): the last object in the reply with a score.

    Raises ValueError when no object in the reply carries a usable score.
    """
    data, score = None, None
    for start in reversed([k for k, char in enumerate(reply) if char == "{"]):
        try:
            value, _ = _DECODER.raw_decode(reply, start)
        except ValueError:
            continue
        if isinstance(value, dict) and "score" in value:
            data, score = value, _read_score(value["score"])
            break
    if data is None:
        raise ValueError(f"the critic gave no JSON object with a score: {reply[:200]!r}")
    if score is None:
        raise ValueError(f"the critic gave no numeric score: {reply[:200]!r}")
    problems = data.get("problems") or []
    return {
        "looks_like": str(data.get("looks_like", "")),
        "problems": [str(p) for p in (problems if isinstance(problems, list) else [problems])][:3],
        "score": min(5, max(1, round(score))),
    }


def critique(png: bytes, text: str, provider: str, model: str) -> tuple[dict, int, int]:
    """The vision critic's verdict on a render sheet, and its (input, output) tokens.

    `provider` "claude" asks Claude through the subscription (one call at a time, from an empty folder). A Claude
    critic only judges: items it shaped in a see-and-fix loop are comparison only, never training data.
    """
    if provider == "claude":
        with _SUB_LOCKS["claude"], tempfile.TemporaryDirectory() as empty:
            result = subs.run_claude(CRITIC_TEXT.format(prompt=text), model, cwd=Path(empty), images=[png])
        return _read_verdict(result.text), result.input_tokens, result.output_tokens
    if provider == "codex":  # GPT-6 through the Codex subscription; it takes the sheet as an image file
        with _SUB_LOCKS["codex"], tempfile.TemporaryDirectory() as empty:
            sheet = Path(empty) / "sheet.png"
            sheet.write_bytes(png)
            result = subs.run_codex(CRITIC_TEXT.format(prompt=text), model, cwd=Path(empty), images=[sheet])
        return _read_verdict(result.text), result.input_tokens, result.output_tokens
    image = "data:image/png;base64," + base64.b64encode(png).decode()
    content = [
        {"type": "text", "text": CRITIC_TEXT.format(prompt=text)},
        {"type": "image_url", "image_url": {"url": image}},
    ]
    messages = [{"role": "user", "content": content}]
    reply, tokens_in, tokens_out = chat(
        provider, model, messages, CRITIC_MAX_TOKENS, CRITIC_TEMPERATURE, CRITIC_REASONING
    )
    return _read_verdict(reply), tokens_in, tokens_out


def _as_dict(scores: object) -> dict:
    return asdict(scores) if is_dataclass(scores) else dict(scores)


def _rank(round_row: dict) -> tuple[float, float]:
    """Best-round order: critic score, then the structure composite."""
    scores = round_row["scores"] or {}
    composite = scores.get("composite")
    composite = scores.get("composite_structure") if composite is None else composite
    return ((round_row["critic"] or {}).get("score") or 0, composite or 0.0)


def _is_done(verdict: dict) -> bool:
    blocking = any(word in p.lower() for p in verdict["problems"] for word in BLOCKING_PROBLEMS)
    return verdict["score"] >= GOOD_SCORE and not blocking


def _revise_text(verdict: dict) -> str:
    problems = "\n".join(f"{k}. {p}" for k, p in enumerate(verdict["problems"], 1)) or "none named"
    return (
        f"A reviewer looked at renders of your item (front-right, back-left, side, top). It looks like: "
        f"{verdict['looks_like']}. Score {verdict['score']}/5. Problems:\n{problems}\n{REVISE_TEXT}"
    )


def generate_item(prompt: dict, teaching: Teaching, examples: list[tuple[str, dict]], index: int) -> dict:
    """Runs the loop for one prompt and returns its row; raises RuntimeError when a teacher call fails.

    A failed critic call keeps that round's item with the error as its verdict and ends the loop. With
    `critiques` 0 there is no critic: one round of checker repairs, no render, and the row's `critic` is None.
    """
    if teaching.critiques > 0 and teaching.critic_provider in SUBSCRIPTIONS:
        rest = subs.find_rest(teaching.critic_provider)
        if rest:  # don't pay for the maker's item when the critic can't look at it
            raise subs.SubscriptionRefused(rest)
    picture = teaching.references / f"{prompt['id']}.png" if teaching.references else None
    picture = picture if picture and picture.exists() else None
    messages = build_messages(prompt, examples, index, picture=picture is not None)
    rounds: list[dict] = []
    tokens = {"input": 0, "output": 0}
    backends: list[str] = []
    best, stalled = None, 0
    use_critic = teaching.critiques > 0
    for round_no in range(1, max(1, teaching.critiques) + 1):
        attempt = _write_item(messages, prompt, teaching, picture)
        tokens["input"] += attempt.input_tokens
        tokens["output"] += attempt.output_tokens
        backends += [b for b in attempt.backends if b not in backends]
        current = {"item": attempt.item, "issues": attempt.issues, "critic": None, "scores": None,
               "tokens": {"input": attempt.input_tokens, "output": attempt.output_tokens}, "notes": "",
               "thinking": attempt.thinking}  # fmt: skip
        rounds.append(current)
        if attempt.item is None:
            current["reply"] = attempt.reply  # in full: a failed answer is the worse side of a preference pair
            current["fail_code"] = resolve_failure(grade_item(attempt.reply, prompt), attempt.reply)
            if round_no == 1:
                break
            stalled += 1
        else:
            current["notes"] = attempt.reply[: attempt.reply.find("{")].strip().removesuffix("```json").strip()
            current["scores"] = _as_dict(grade_item(attempt.reply, prompt))
            if not use_critic:
                best = 0
                break
            png = render_sheet(build_lowpoly(attempt.item, attempt.voxels))
            (teaching.out / f"{prompt['id']}.r{round_no}.png").write_bytes(png)
            try:
                verdict, used_in, used_out = critique(
                    png, prompt["text"], teaching.critic_provider, teaching.critic_model
                )
            except subs.SubscriptionRefused:
                raise  # a resting or capped subscription: no row now, so the prompt is retried after the rest
            except (RuntimeError, ValueError) as err:
                verdict = None
                current["critic"] = {"error": str(err)}
            else:
                current["critic"] = verdict
                current["tokens"]["critic_input"], current["tokens"]["critic_output"] = used_in, used_out
                tokens["input"] += used_in
                tokens["output"] += used_out
            if best is None or _rank(current) > _rank(rounds[best]):
                best, stalled = round_no - 1, 0
            else:
                stalled += 1
            if verdict is None or _is_done(verdict):
                break
        if stalled >= STALL_ROUNDS or round_no == teaching.critiques:
            break
        if attempt.item is not None:
            messages.append({"role": "user", "content": _revise_text(current["critic"])})
    kept = rounds[best] if best is not None else None
    teacher = {"provider": teaching.provider, "model": teaching.model, "reasoning_effort": teaching.reasoning}
    if backends:  # provider `inkling`: which servers answered, in first-use order
        teacher["backend"] = ",".join(backends)
    return {
        "id": prompt["id"],
        "prompt": prompt,
        "notes": kept["notes"] if kept else "",
        "thinking": kept["thinking"] if kept else "",
        "item": kept["item"] if kept else None,
        "teacher": teacher,
        "comparison_only": teaching.comparison_only,
        "reference": {"image": picture.name, "sha1": hashlib.sha1(picture.read_bytes()).hexdigest()}
        if picture
        else None,
        "critic": {"provider": teaching.critic_provider, "model": teaching.critic_model} if use_critic else None,
        "rounds": rounds,
        "best_round": best + 1 if best is not None else None,
        "scores": kept["scores"] if kept else None,
        "tokens": tokens,
    }


def _read_prompts(path: Path) -> list[dict]:
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def _resume_rows(rows_path: Path) -> set[str]:
    """The ids already in rows.jsonl, after dropping a torn last line left by an interrupted write."""
    if not rows_path.exists():
        return set()
    lines = rows_path.read_text().splitlines()
    rows = []
    for k, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if k != len(lines) - 1:
                raise
            sys.stdout.write(f"dropping a torn last line of {rows_path}\n")
            rows_path.write_text("".join(f"{kept}\n" for kept in lines[:k]))
    return {row["id"] for row in rows}


def _set_aside_failed(rows_path: Path) -> int:
    """Moves rows without an item from rows.jsonl to failed.jsonl beside it (kept as a record), so they run again.

    Returns how many were moved.
    """
    if not rows_path.exists():
        return 0
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    failed = [r for r in rows if r.get("item") is None]
    if failed:
        with rows_path.with_name("failed.jsonl").open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in failed)
        rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows if r.get("item") is not None))
    return len(failed)


def _check_folder(out: Path, comparison_only: bool) -> None:
    """Keeps comparison-only items and training items in separate folders; marks a comparison folder.

    Raises SystemExit when `out` already holds the other kind.
    """
    marked, has_rows = (out / COMPARISON_MARKER).exists(), (out / "rows.jsonl").exists()
    if comparison_only and has_rows and not marked:
        raise SystemExit(f"{out} holds training items; write comparison-only items to a folder of their own")
    if not comparison_only and marked:
        raise SystemExit(f"{out} is a comparison-only folder; write training items to a folder of their own")
    if comparison_only:
        (out / COMPARISON_MARKER).write_text(
            "Comparison only: items made by Claude. Never use them for training or distillation.\n"
        )


def _verify_critic(teaching: Teaching) -> None:
    """Raises SystemExit when the critic cannot judge the guide's example render, before any prompt is spent."""
    item = json.loads((EXAMPLES_DIR / GUIDE_EXAMPLE).read_text())
    png = render_sheet(build_lowpoly(item))
    try:
        critique(png, item.get("name", "an item"), teaching.critic_provider, teaching.critic_model)
    except (RuntimeError, ValueError) as err:
        raise SystemExit(
            f"the critic {teaching.critic_provider}/{teaching.critic_model} failed on a test render: {err}; "
            "check --critic-provider, --critic-model and the provider key"
        ) from err


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a teacher model for items, with a vision critic in the loop.")
    parser.add_argument("--prompts", type=Path, help="a JSON list or JSONL of prompts (id, text, grid, airborne)")
    parser.add_argument("--seed", type=int, help="generate prompts with worlds.gen.item_prompts instead")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--split", choices=("train", "held_out"), default="train")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", choices=sorted({*PROVIDERS, *SUBSCRIPTIONS}), default="mistral")
    parser.add_argument("--model", help="default: the pinned model in MAKER_MODELS, else the provider's default")
    parser.add_argument("--reasoning", choices=REASONING_EFFORTS, help="the maker's reasoning effort (API makers)")
    parser.add_argument("--max-tokens", type=int, default=TEACHER_MAX_TOKENS, help="the maker's reply budget")
    parser.add_argument("--reference-images", type=Path, help="a folder of <prompt id>.png pictures to build from")
    parser.add_argument("--critic-provider", choices=sorted({*PROVIDERS, "claude", "codex"}), default="openrouter")
    parser.add_argument("--critic-model", default=CRITIC_MODEL)
    parser.add_argument("--repairs", type=int, default=REPAIRS)
    parser.add_argument("--critiques", type=int, default=CRITIQUES, help="critic rounds; 0 = checker repairs only")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--retry-failed", action="store_true", help="run again the prompts whose row has no item")
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    if (args.prompts is None) == (args.seed is None):
        parser.error("give exactly one of --prompts or --seed")
    if args.env_file:
        read_env_file(args.env_file)
    model = args.model or MAKER_MODELS.get(args.provider) or PROVIDERS[args.provider][2]
    if args.reasoning and args.provider in SUBSCRIPTIONS:
        parser.error("--reasoning applies to API makers only")
    if model is None:
        parser.error(f"--provider {args.provider} has no default model; pass --model")
    if args.prompts:
        prompts = _read_prompts(args.prompts)
    else:
        prompts = [asdict(p) for p in generate_item_prompts(args.seed, args.n, args.split)]
    prompts = prompts[: args.limit] if args.limit else prompts
    args.out.mkdir(parents=True, exist_ok=True)
    _check_folder(args.out, args.provider in COMPARISON_ONLY_MAKERS)
    rows_path = args.out / "rows.jsonl"
    done = _resume_rows(rows_path)
    if args.retry_failed:
        moved = _set_aside_failed(rows_path)
        sys.stdout.write(f"retrying {moved} failed prompt(s); their first rows are kept in failed.jsonl\n")
        done = _resume_rows(rows_path)
    teaching = Teaching(args.provider, model, args.critic_provider, args.critic_model, args.out, args.repairs,
                        args.critiques, args.reasoning, args.max_tokens, args.reference_images)  # fmt: skip
    examples = load_examples()
    todo = [(k, p) for k, p in enumerate(prompts) if p["id"] not in done]
    if todo and teaching.critiques > 0:
        _verify_critic(teaching)
    with ThreadPoolExecutor(max_workers=args.workers) as pool, rows_path.open("a") as rows:
        futures = {pool.submit(generate_item, p, teaching, examples, k): p["id"] for k, p in todo}
        for future in as_completed(futures):
            try:
                row = future.result()
            except subs.SubscriptionTimeout as err:  # one slow call: skip this prompt, a later pass retries it
                sys.stdout.write(f"{futures[future]}: SKIPPED {err}; retried in a later pass\n")
                sys.stdout.flush()
                continue
            except subs.SubscriptionRefused as err:  # a resting critic: stop the pass, the rest retry later
                sys.stdout.write(f"{futures[future]}: PAUSED {err}; stopping this pass\n")
                sys.stdout.flush()
                pool.shutdown(wait=True, cancel_futures=True)
                break
            except Exception as err:  # one prompt's failure must not lose the batch's other rows
                sys.stdout.write(f"{futures[future]}: ERROR {type(err).__name__}: {str(err)[:200]}\n")
                sys.stdout.flush()
                continue
            rows.write(json.dumps(row) + "\n")
            rows.flush()
            kept = row["rounds"][row["best_round"] - 1] if row["best_round"] else None
            score = (kept["critic"] or {}).get("score") if kept else None
            sys.stdout.write(
                f"{row['id']}: {'kept round ' + str(row['best_round']) if kept else 'FAIL'}, critic {score}, "
                f"{len(row['rounds'])} round(s), {row['tokens']['input']} in / {row['tokens']['output']} out tokens\n"
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
