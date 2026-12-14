"""What a good world looks like: researched rules teachers follow, and a fixed shape for the model's thinking.

The rules, the teacher preamble and the thinking shape live in `design_guide.json` (each rule with its
evidence and sources). `build_design_guide(world_type)` gives a teacher the universal rules plus only that
world type's; `check_thinking` lists the thinking steps a text skips, for the data filters and the refiner.
"""

import json
import re
from functools import cache
from pathlib import Path

GUIDE_PATH = Path(__file__).with_name("design_guide.json")


@cache
def get_design_guide() -> dict:
    """The design guide as stored: preamble, thinking shape and rules."""
    return json.loads(GUIDE_PATH.read_text())


THINKING_STEPS: tuple[str, ...] = tuple(get_design_guide()["thinking"]["steps"])
MAX_THINKING_LINES: int = get_design_guide()["thinking"]["max_lines"]
_STEP_LINE = re.compile(r"^\s*(" + "|".join(THINKING_STEPS) + r")\s*:", re.MULTILINE)


def resolve_rules(world_type: str | None) -> list[dict]:
    """The rules that apply to `world_type` (all of them when None), universal ones first."""
    rules = get_design_guide()["rules"]
    if world_type is None:
        return rules
    return [r for r in rules if r["applies_to"] == "all" or world_type in r["applies_to"].replace(" ", "").split(",")]


def build_design_guide(world_type: str | None = None) -> str:
    """The preamble, the rules for `world_type` and the thinking shape with its worked example, as prompt text."""
    guide = get_design_guide()
    thinking = guide["thinking"]
    rules = "\n".join(f"{r['id']}. {r['rule']}" for r in resolve_rules(world_type))
    lines = "\n".join(f"{step}: {thinking['line_contents'][step]}" for step in THINKING_STEPS)
    return (
        f"{guide['preamble']}\n\nRules:\n{rules}\n\n"
        f"Thinking: at most {MAX_THINKING_LINES} short lines, one per step, each starting with its name:\n{lines}\n\n"
        f"Example thinking for {thinking['worked_example']['prompt']!r}:\n{thinking['worked_example']['thinking']}"
    )


def check_thinking(text: str) -> list[str]:
    """The thinking steps missing from `text`, in order, plus "short" when it runs too long."""
    found = {m.group(1) for m in _STEP_LINE.finditer(text)}
    missing = [step for step in THINKING_STEPS if step not in found]
    if len([line for line in text.splitlines() if line.strip()]) > MAX_THINKING_LINES:
        missing.append("short")
    return missing
