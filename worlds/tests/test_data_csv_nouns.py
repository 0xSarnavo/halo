"""Mistral noun-finish checks without network."""

import json

from worlds.data.csv_nouns import finish


def test_finish_filters_and_majority_grid():
    prompts = [{"id": f"p{i}", "grid": grid} for i, grid in enumerate((16, 24, 24, 32, 24, 16, 24, 24, 24))]
    names = ["a bird feeder", "bird feeder", "bird feeder", "clocktower", "clocktower", "car", "car", "frame", "frame"]
    batch = {"prompts": prompts, "reply": json.dumps([{"id": p["id"], "noun": name} for p, name in zip(prompts, names)])}
    rows = finish([batch])
    assert rows == [{"name": "bird feeder", "grid": 24, "csv_prompts": ["p0", "p1", "p2"]}]
