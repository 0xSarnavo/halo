"""Held-out scan regression tests."""

import json

import pytest

from worlds.data.blocklist import find_held_out, load_terms
from worlds.gen.item_prompts import HELD_OUT_SIBLINGS


def test_all_nouns_and_plurals():
    assert len(HELD_OUT_SIBLINGS) == 60
    for noun in HELD_OUT_SIBLINGS:
        assert noun in find_held_out(f"a {noun}")
        assert noun in find_held_out(f"a {noun}s")


def test_near_names_and_boundaries():
    assert "go-kart" in find_held_out("go kart")
    assert "bean bag" in find_held_out("beanbag")
    assert "clock tower" in find_held_out("clocktower")
    assert "go-kart" not in find_held_out("karting")
    assert "crown" not in find_held_out("a crowned king")
    assert "crown" in find_held_out("tree crown")


def test_unresolved_ask_refused(tmp_path):
    rows = json.loads(json.dumps(load_terms()))
    rows[0]["ask"] = ["check me"]
    path = tmp_path / "blocklist.json"
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="ask"):
        load_terms(path)
