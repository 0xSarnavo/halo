"""Prompt generation checks."""

import json

from worlds.data.blocklist import find_held_out
from worlds.gen.item_prompts import generate_item_prompts


def test_generator_deterministic_and_clean(tmp_path):
    before = generate_item_prompts(0, 3, "held_out")
    from worlds.data.make_prompts import generator, write_prompts

    rows = generator(2, 1000)
    assert rows == generator(2, 1000)
    assert len(rows) == 480
    assert len({r["text"] for r in rows}) == len(rows)
    assert all(not find_held_out(r["text"]) for r in rows)
    assert sum(r["bare"] for r in rows) == 240
    write_prompts(rows, tmp_path)
    assert (tmp_path / "bare.jsonl").read_text().count("\n") == 240
    assert before == generate_item_prompts(0, 3, "held_out")


def test_nouns_one_bare_and_no_duplicate(tmp_path):
    from worlds.data.make_prompts import nouns, write_prompts

    source = tmp_path / "nouns.json"
    source.write_text(json.dumps([{"name": "bird feeder", "grid": 24}]))
    rows = nouns(source, 3, 2000)
    write_prompts(rows, tmp_path / "out")
    assert sum(row["bare"] for row in rows) == 1
    assert len({row["text"] for row in rows}) == 3
