"""Tests for the offline SFT review page."""

import json
from pathlib import Path

from worlds.data.build_files import assistant
from worlds.data.sample_page import make_page


def test_page_has_one_rendered_card_and_escaped_text(monkeypatch):
    """The page embeds a render without letting row text become markup."""
    monkeypatch.setattr("worlds.data.sample_page.build_lowpoly", lambda item: item)
    monkeypatch.setattr("worlds.data.sample_page.render_sheet", lambda model: b"\x89PNG\r\n")
    item = json.loads((Path(__file__).resolve().parents[1] / "items/examples/bed.json").read_text())
    row = {"row_id": "one", "prompt_text": "a bed", "grid": item["grid"], "item": item,
           "parts_line": "Parts: bed", "teacher_model": "fixture-model", "teacher_route": "api"}
    row["prompt_text"] = "a <bed>"
    row["prompt"] = [{"role": "user", "content": "a <bed>"}, assistant(row, "P")]
    page = make_page([row], 1, 7)
    assert page.count("<article>") == 1
    assert "a &lt;bed&gt;" in page
    assert "data:image/png;base64," in page
