"""Tests for the item prompt generator: seeded, held-out nouns kept out of train, modifiers fit the design."""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worlds.gen.item_prompts import (
    CATEGORIES,
    COLOUR_CATEGORIES,
    COLOURS,
    HELD_OUT_SIBLINGS,
    MATERIALS,
    MIX,
    NOUN_ROWS,
    NOUNS,
    NOUNS_BY_NAME,
    OTHER_CATEGORY_DISTRACTORS,
    SAME_CATEGORY_DISTRACTORS,
    SHAPES,
    SIZES,
    build_item_prompt,
    generate_item_prompts,
)
from worlds.items.format import GRIDS, PALETTE

TRAIN = generate_item_prompts(0, 4000)
HELD = generate_item_prompts(1, 1000, "held_out")
CATEGORY_SIZES = {"vehicles": 40, "animals": 50, "furniture": 35, "nature": 30, "buildings": 35, "objects": 50,
                  "food": 30, "fantasy": 30}  # fmt: skip


def test_same_seed_same_prompts_and_index_independent():
    assert generate_item_prompts(5, 50) == generate_item_prompts(5, 50)
    assert generate_item_prompts(5, 50)[:10] == generate_item_prompts(5, 10)
    assert generate_item_prompts(5, 50) != generate_item_prompts(6, 50)
    assert generate_item_prompts(5, 50, "held_out") != generate_item_prompts(5, 50)
    assert build_item_prompt(5, 37, "held_out") == generate_item_prompts(5, 40, "held_out")[37]


def test_exactly_300_nouns_in_the_designed_categories():
    assert len(NOUNS) == 300 and len(NOUNS_BY_NAME) == 300
    assert Counter(n.category for n in NOUNS) == CATEGORY_SIZES
    assert set(CATEGORIES) == set(NOUN_ROWS)
    for noun in NOUNS:
        assert noun.grid in GRIDS and noun.shape in SHAPES, noun


def test_held_out_is_a_fifth_of_each_category_with_a_train_sibling():
    held = Counter(NOUNS_BY_NAME[h].category for h in HELD_OUT_SIBLINGS)
    assert held == {c: n // 5 for c, n in CATEGORY_SIZES.items()}
    for noun, sibling in HELD_OUT_SIBLINGS.items():
        assert sibling in NOUNS_BY_NAME and sibling not in HELD_OUT_SIBLINGS, (noun, sibling)
    train_nouns = {p.noun for p in TRAIN}
    assert set(HELD_OUT_SIBLINGS.values()) <= train_nouns


def test_no_held_out_noun_in_train():
    for prompt in TRAIN:
        assert prompt.noun not in HELD_OUT_SIBLINGS, prompt.text
        assert not set(prompt.distractors) & set(HELD_OUT_SIBLINGS), prompt
    assert {p.noun for p in HELD} == set(HELD_OUT_SIBLINGS)


def test_categories_cycle_by_index():
    assert [p.category for p in TRAIN[:16]] == list(CATEGORIES) * 2


def test_distractors_exclude_the_truth_and_mix_categories():
    for prompt in TRAIN + HELD:
        assert prompt.noun not in prompt.distractors
        assert HELD_OUT_SIBLINGS.get(prompt.noun) not in prompt.distractors
        assert len(set(prompt.distractors)) == SAME_CATEGORY_DISTRACTORS + OTHER_CATEGORY_DISTRACTORS
        same = sum(NOUNS_BY_NAME[d].category == prompt.category for d in prompt.distractors)
        assert same == SAME_CATEGORY_DISTRACTORS, prompt


def test_shares_match_the_mix():
    def mix(prompt) -> str:
        if any(m["kind"] == "extra" for m in prompt.modifiers):
            return "extra"
        return ("bare", "one", "two")[len(prompt.modifiers)]

    counts = Counter(mix(p) for p in TRAIN)
    for name, share in MIX:
        assert abs(counts[name] / len(TRAIN) - share) < 0.03, (name, counts)


def test_colour_words_only_on_allowed_categories_and_families_exist():
    families = {family for _, family in PALETTE.values()}

    def named(family):
        return {family} if isinstance(family, str) else set(family)

    assert set().union(*map(named, [*COLOURS.values(), *MATERIALS.values()])) <= families
    for prompt in TRAIN + HELD:
        kinds = [m["kind"] for m in prompt.modifiers]
        if "colour" in kinds or "material" in kinds:
            assert prompt.category in COLOUR_CATEGORIES, prompt.text
        assert not {"colour", "material"} <= set(kinds), prompt.text
        assert len(kinds) == len(set(kinds)), prompt.text
        assert prompt.colour_family is None or named(prompt.colour_family) <= families
        assert (prompt.colour_family is None) == ("colour" not in kinds and "material" not in kinds)


def test_text_names_the_noun_and_every_modifier():
    for prompt in TRAIN + HELD:
        assert prompt.noun in prompt.text and prompt.text.startswith(("a ", "an ")), prompt.text
        for modifier in prompt.modifiers:
            assert modifier["word"] in prompt.text, prompt.text
        assert "  " not in prompt.text and prompt.text == prompt.text.strip()
    assert any(p.text.startswith("an ") for p in TRAIN) and any(p.text == "a unicorn" for p in HELD)


def test_size_words_shift_the_grid_one_step():
    for prompt in TRAIN:
        size = next((m["word"] for m in prompt.modifiers if m["kind"] == "size"), None)
        base = GRIDS.index(NOUNS_BY_NAME[prompt.noun].grid)
        step = SIZES.get(size, 0)
        assert prompt.grid == GRIDS[min(max(base + step, 0), len(GRIDS) - 1)], prompt


def test_floating_island_makes_the_item_airborne():
    floating = [p for p in TRAIN if any(m["word"] == "on a floating island" for m in p.modifiers)]
    assert floating and all(p.airborne for p in floating)
