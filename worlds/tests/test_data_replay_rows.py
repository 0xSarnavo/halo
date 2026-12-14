"""Replay row shape checks without network."""

from worlds.data.replay_rows import build_replay


def test_fake_reply_shape_and_empty_drop():
    row = build_replay(7, "How are you?", "I am well.", "I should answer briefly.")
    assert row["teacher_model"] == "thinkingmachines/Inkling-2-Mini"
    assert [m["role"] for m in row["prompt"]] == ["user", "assistant"]
    assert row["prompt"][1]["reasoning_content"] == "I should answer briefly."
    assert build_replay(8, "Hello", "", "thinking") is None
