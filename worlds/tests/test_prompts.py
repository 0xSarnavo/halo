"""Tests for the prompt generator: seeded, splits kept apart, every named thing is in the text."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worlds.format.schema import get_catalog
from worlds.gen.prompts import (
    DETAILED_SHARE,
    HELD_OUT_TYPES,
    OUTSIDE_LIBRARY,
    PARTS_SHARE,
    SETTINGS,
    TRAIN_TYPES,
    build_prompt,
    generate_prompts,
    resolve_pool,
)

MANY = generate_prompts(0, 3000) + generate_prompts(1, 1000, "held_out")


def test_same_seed_same_prompts_and_index_independent():
    assert generate_prompts(5, 50) == generate_prompts(5, 50)
    assert generate_prompts(5, 50)[:10] == generate_prompts(5, 10)
    assert generate_prompts(5, 50) != generate_prompts(6, 50)
    assert build_prompt(5, 7, "forest") == build_prompt(5, 7, "forest")


def test_splits_keep_world_types_apart():
    train = {p.world_type for p in generate_prompts(0, 600)}
    held = {p.world_type for p in generate_prompts(0, 600, "held_out")}
    assert train == set(TRAIN_TYPES) and held == set(HELD_OUT_TYPES)


def test_things_are_named_in_the_text_and_exist():
    catalog = get_catalog()
    for prompt in MANY:
        assert 2 <= len(prompt.things) <= 5, prompt.text
        for thing in prompt.things:
            assert thing["said"] in prompt.text, (thing, prompt.text)
            if "use" in thing:
                assert prompt.world_type in catalog[thing["use"]]["types"], (thing, prompt.world_type)
            else:
                assert thing["name"] in OUTSIDE_LIBRARY[prompt.world_type] and thing["name"] not in catalog


def test_shares_match_the_design():
    detailed = sum(p.detailed for p in MANY) / len(MANY)
    parts = sum(p.needs_parts for p in MANY) / len(MANY)
    assert abs(detailed - DETAILED_SHARE) < 0.04 and abs(parts - PARTS_SHARE) < 0.03
    assert all(p.needs_parts == any("name" in t for t in p.things) for p in MANY)


def test_text_is_clean():
    for prompt in MANY:
        text = prompt.text
        assert text[0].isupper() and text.endswith(".") and "  " not in text, text
        for bad in (" a a", " a an ", " an a ", " a e", " a o", " a i"):
            assert bad not in f" {text.lower()}", text
        assert len(text) < 300, text


def test_prompts_vary():
    texts = [p.text for p in generate_prompts(0, 2000)]
    assert len(set(texts)) > 0.99 * len(texts)


def test_every_setting_has_a_sensible_pool():
    catalog = get_catalog()
    for world_type, settings in SETTINGS.items():
        for setting, items in settings.items():
            assert set(items) <= set(catalog), (setting, set(items) - set(catalog))
            assert len(resolve_pool(world_type, setting)) >= 8, setting


def test_kitchens_get_kitchen_things():
    for prompt in generate_prompts(0, 3000):
        if prompt.setting == "kitchen":
            assert not {t.get("use") for t in prompt.things} & {"bed", "sofa", "bookshelf"}, prompt.text
