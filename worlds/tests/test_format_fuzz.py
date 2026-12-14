"""Random damage to the example plans and to model text: the checker and the parser must never raise."""

import copy
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worlds.format.schema import ERROR_CODES, WARNING_CODES, check_plan, parse_plan

EXAMPLES = Path(__file__).resolve().parents[1] / "format" / "examples"
POOL = [None, True, -1, 10**400, float("nan"), "", "x" * 10_000, [], {}, [[]], "lake", 0.5, [1, 2, 3]]


def _nodes(value, path=()):
    yield path
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _nodes(child, (*path, key))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from _nodes(child, (*path, i))


def _mutate(plan: dict, rng: random.Random) -> dict:
    plan = copy.deepcopy(plan)
    path = rng.choice(list(_nodes(plan))[1:])
    parent = plan
    for key in path[:-1]:
        parent = parent[key]
    action = rng.random()
    if action < 0.6:
        parent[path[-1]] = copy.deepcopy(rng.choice([*POOL, plan]))
    elif action < 0.8:
        del parent[path[-1]]
    elif isinstance(parent, list):
        parent.append(copy.deepcopy(parent[path[-1]]))
    else:
        parent[f"{path[-1]}_copy"] = copy.deepcopy(parent[path[-1]])
    return plan


def test_mutations_never_raise():
    rng = random.Random(0)
    known = set(ERROR_CODES + WARNING_CODES)
    examples = [json.loads(p.read_text()) for p in sorted(EXAMPLES.glob("*.json"))]
    for _ in range(3000):
        plan = examples[rng.randrange(len(examples))]
        for _ in range(rng.randint(1, 3)):
            plan = _mutate(plan, rng)
        for issue in check_plan(plan):
            assert issue.code in known and len(issue.message) <= 200


def test_text_damage_never_raises():
    rng = random.Random(1)
    text = json.dumps(json.loads((EXAMPLES / "mountain_lake_cabin.json").read_text()))
    for _ in range(2000):
        cut = text[: rng.randrange(len(text) + 1)]
        at = rng.randrange(len(cut) + 1)
        damaged = cut[:at] + rng.choice(["{", "}", '"', ",", "]", "NaN", "{}", "thinking"]) + cut[at:]
        plan, issues = parse_plan(damaged)
        assert (plan is None) == bool(issues)
