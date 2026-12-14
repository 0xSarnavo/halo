"""Tests for the world checks: each one flags the world built to break it and passes a sound one."""

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worlds.grader.world_checks import (
    check_focus_visible,
    check_nouns,
    check_overlaps,
    check_pair_gaps,
    check_stage_fit,
    check_tree_clumps,
    find_focus,
)
from worlds.solver.solve import solve

EXAMPLES = Path(__file__).resolve().parents[1] / "format" / "examples"


def _example(name: str) -> dict:
    return json.loads((EXAMPLES / f"{name}.json").read_text())


def _flat(objects, scatter=(), size=60):
    return {"version": "world.v1", "terrain": {"preset": "flat", "size": size}, "sky": {"preset": "day"},
            "objects": list(objects), "scatter": list(scatter)}  # fmt: skip


def test_nouns_counts_use_and_name_only():
    plan = _flat(
        [{"id": "red_canoe", "use": "rock", "at": [0, 0]}, {"id": "a", "name": "piano", "parts": [], "at": [1, 1]}]
    )
    things = [{"use": "canoe", "noun": "canoe", "count": 1}, {"name": "piano", "noun": "piano", "count": 1}]
    check = check_nouns(plan, things)
    assert check.score == 0.5 and "canoe" in check.detail
    plan["scatter"] = [{"item": "pine", "area": "everywhere", "count": 5}]
    assert check_nouns(plan, [{"use": "pine", "noun": "pines", "count": 20}]).score == 0.25


def test_overlaps_flags_objects_inside_each_other():
    apart = solve(_flat([{"id": "a", "use": "cabin", "at": [-10, 0]}, {"id": "b", "use": "cabin", "at": [10, 0]}]))
    inside = solve(_flat([{"id": "a", "use": "cabin", "at": [0, 0]}, {"id": "b", "use": "cabin", "at": [0.5, 0]}]))
    assert check_overlaps(apart).score == 1.0 and check_overlaps(inside).score < 1.0


def test_stage_fit_wants_a_readable_focus():
    small = solve(_flat([{"id": "c", "use": "cabin", "at": [0, 0]}], size=200))
    good = solve(_flat([{"id": "c", "use": "cabin", "at": [0, 0], "scale": 1.4}], size=60))
    things = [{"use": "cabin"}]
    assert check_stage_fit(small, find_focus(small, things)).score < 0.5
    assert check_stage_fit(good, find_focus(good, things)).score == 1.0


def test_focus_visible_flags_a_tall_thing_in_front():
    hidden = solve(_flat([{"id": "c", "use": "cabin", "at": [0, 0]}, {"id": "t", "use": "skyscraper", "at": [8, 8]}]))
    behind = solve(
        _flat([{"id": "c", "use": "cabin", "at": [0, 0]}, {"id": "t", "use": "skyscraper", "at": [-12, -12]}])
    )
    things = [{"use": "cabin"}]
    assert check_focus_visible(hidden, find_focus(hidden, things)).score < 1.0
    assert check_focus_visible(behind, find_focus(behind, things)).score == 1.0


def test_pair_gaps_use_researched_distances():
    room = _example("cozy_room")
    assert "sofa-coffee_table 0.40" in check_pair_gaps(solve(room)).detail
    far = copy.deepcopy(room)
    far["objects"][2]["place"]["dist"] = 1.5
    assert check_pair_gaps(solve(far)).score < check_pair_gaps(solve(room)).score


def test_tree_clumps_prefers_clumps_to_an_even_spread():
    clumped = solve(
        _flat(
            [{"id": "b", "use": "boulder", "at": [0, 0]}],
            [{"item": "pine", "around": "b", "radius": 8, "count": 15}],
            100,
        )
    )
    spread = solve(
        _flat(
            [{"id": "b", "use": "boulder", "at": [0, 0]}], [{"item": "pine", "area": "everywhere", "count": 12}], 200
        )
    )
    assert check_tree_clumps(clumped).score == 1.0
    assert check_tree_clumps(spread).score < 1.0
