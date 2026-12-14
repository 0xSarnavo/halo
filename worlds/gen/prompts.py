"""Seeded prompt generator: world type x setting x time x mood x 2-5 named things.

The same seed always gives the same prompts, so the judges' fresh test is `--seed <new>`. Each prompt
carries the things it names (library ids, or names of objects to build from parts) for the grader's
noun check. Training uses the train types only; village and snow never appear there.

    python -m worlds.gen.prompts --seed 0 --n 10 --split train
"""

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass

from worlds.format.schema import get_catalog

TRAIN_TYPES = ("room", "street", "forest", "mountain_lake", "desert", "beach")
HELD_OUT_TYPES = ("village", "snow")
DETAILED_SHARE = 0.3
PARTS_SHARE = 0.15

_LAKE_ITEMS = (
    "pine",
    "fir",
    "birch",
    "bush",
    "reeds",
    "grass_tuft",
    "flowers",
    "rock",
    "boulder",
    "cliff",
    "log",
    "stump",
    "waterfall",
    "river",
    "dock",
    "canoe",
    "rowboat",
    "sailboat",
    "cabin",
    "tent",
    "campfire",
    "picnic_table",
    "bench",
    "signpost",
    "bridge",
    "stone_wall",
    "lantern",
)
_BEACH_ITEMS = (
    "palm",
    "beach_umbrella",
    "beach_towel",
    "sun_lounger",
    "sandcastle",
    "surfboard",
    "beach_hut",
    "lifeguard_tower",
    "cafe",
    "dock",
    "rowboat",
    "sailboat",
    "buoy",
    "rock",
    "bush",
    "grass_tuft",
    "picnic_table",
    "flagpole",
    "market_stall",
    "bench",
    "bicycle",
    "trash_can",
    "campfire",
    "lighthouse",
    "crate",
)
_VILLAGE_ITEMS = (
    "house",
    "cottage",
    "church",
    "barn",
    "shed",
    "windmill",
    "well",
    "fountain",
    "market_stall",
    "cafe",
    "shop",
    "oak",
    "pine",
    "birch",
    "bush",
    "flowers",
    "grass_tuft",
    "fence",
    "stone_wall",
    "gate",
    "haystack",
    "lamp_post",
    "bench",
    "bicycle",
    "car",
    "crate",
    "barrel",
    "street_sign",
    "mailbox",
    "flagpole",
    "pond",
    "river",
    "bridge",
)
SETTINGS: dict[str, dict[str, tuple[str, ...]]] = {
    "room": {
        "living room": ("sofa", "armchair", "coffee_table", "tv", "bookshelf", "floor_lamp", "potted_plant",
                        "fireplace", "picture_frame", "window", "wall_clock", "table_lamp", "book_stack", "mug"),
        "bedroom": ("bed", "wardrobe", "table_lamp", "potted_plant", "window", "picture_frame", "desk", "chair",
                    "book_stack", "wall_clock", "floor_lamp", "armchair"),
        "small study": ("desk", "chair", "bookshelf", "laptop", "table_lamp", "book_stack", "mug", "armchair",
                        "window", "potted_plant", "wall_clock", "picture_frame"),
        "kitchen": ("kitchen_counter", "fridge", "stove", "table", "chair", "mug", "window", "potted_plant",
                    "wall_clock", "planter"),
        "studio apartment": ("bed", "sofa", "kitchen_counter", "fridge", "stove", "table", "chair", "desk", "laptop",
                             "tv", "potted_plant", "window"),
        "reading nook": ("armchair", "bookshelf", "floor_lamp", "book_stack", "mug", "window", "potted_plant",
                         "table_lamp", "coffee_table", "lantern"),
    },
    "street": {
        "city street": ("apartment", "skyscraper", "shop", "cafe", "car", "bus", "bicycle", "lamp_post",
                        "traffic_light", "street_sign", "bus_stop", "hydrant", "trash_can", "bench", "planter", "oak",
                        "bush", "mailbox"),
        "quiet town street": ("house", "shop", "cafe", "church", "oak", "bush", "bench", "lamp_post", "car",
                              "bicycle", "mailbox", "fence", "trash_can", "flowers", "gate", "street_sign"),
        "downtown corner": ("skyscraper", "apartment", "shop", "cafe", "bus", "car", "traffic_light", "crosswalk",
                            "bus_stop", "hydrant", "lamp_post", "trash_can", "street_sign", "bicycle"),
        "small square": ("fountain", "cafe", "shop", "church", "bench", "lamp_post", "oak", "planter",
                         "market_stall", "flowers", "bicycle", "table", "chair", "trash_can", "flagpole"),
    },
    "forest": {
        "forest clearing": ("oak", "birch", "pine", "fir", "bush", "fern", "grass_tuft", "flowers", "mushroom", "log",
                            "stump", "rock", "boulder", "tent", "campfire", "cabin", "picnic_table", "pond",
                            "signpost", "bench"),
        "dense pine forest": ("pine", "fir", "fern", "mushroom", "log", "stump", "rock", "boulder", "cabin", "tent",
                              "campfire", "dead_tree", "river", "bridge"),
        "oak woodland": ("oak", "birch", "bush", "fern", "flowers", "grass_tuft", "log", "stump", "rock", "cottage",
                         "barn", "windmill", "well", "fence", "stone_wall", "gate", "haystack", "shed", "pond"),
        "birch grove": ("birch", "bush", "fern", "flowers", "grass_tuft", "mushroom", "log", "rock", "bench",
                        "picnic_table", "pond", "river", "bridge", "shed"),
    },
    "mountain_lake": {"mountain lake": _LAKE_ITEMS, "alpine lake valley": _LAKE_ITEMS, "lake between peaks": _LAKE_ITEMS},
    "desert": {
        "desert": ("cactus", "cactus_small", "tumbleweed", "dead_tree", "rock", "rock_small", "boulder", "rock_arch",
                   "tent", "campfire", "well", "car", "crate", "barrel", "palm", "pond"),
        "desert canyon": ("cliff", "rock_arch", "boulder", "rock", "cactus", "dead_tree", "tumbleweed", "campfire",
                          "tent"),
        "sand dunes": ("cactus", "tumbleweed", "rock", "palm", "tent", "campfire", "crate", "barrel", "well"),
        "dry desert plain": ("cactus", "cactus_small", "tumbleweed", "dead_tree", "rock_small", "boulder", "car",
                             "well", "crate", "barrel"),
    },
    "beach": {
        "sandy beach": _BEACH_ITEMS,
        "tropical beach": _BEACH_ITEMS,
        "rocky cove": ("cliff", "rock", "boulder", "rock_arch", "lighthouse", "rowboat", "sailboat", "buoy", "dock",
                       "campfire", "tent", "grass_tuft", "bush"),
        "quiet seaside": _BEACH_ITEMS,
    },
    "village": {
        "small village": _VILLAGE_ITEMS,
        "village square": ("fountain", "church", "cafe", "shop", "market_stall", "well", "bench", "lamp_post",
                           "flagpole", "oak", "flowers", "crate", "barrel", "bicycle"),
        "hillside village": _VILLAGE_ITEMS,
        "farming village": ("barn", "haystack", "windmill", "cottage", "shed", "fence", "well", "oak", "bush", "gate",
                            "crate", "barrel", "pond"),
    },
    "snow": {
        "snowy forest": ("pine", "fir", "birch", "dead_tree", "rock", "boulder", "log", "stump", "cabin", "cottage",
                         "tent", "campfire", "shed", "fence", "signpost", "lantern", "lamp_post"),
        "snow-covered valley": ("pine", "fir", "cabin", "cottage", "house", "shed", "fence", "rock", "boulder",
                                "signpost", "mailbox", "lamp_post", "lake"),
        "winter campsite": ("tent", "campfire", "log", "stump", "pine", "fir", "rock", "lantern", "signpost"),
        "frozen lakeshore": ("pine", "birch", "rock", "boulder", "cabin", "log", "stump", "signpost", "lantern",
                             "fence"),
    },
}  # fmt: skip
PLURAL_SETTINGS = {"sand dunes"}
OUTSIDE_LIBRARY = {
    "room": ("piano", "aquarium", "grandfather clock", "record player", "easel", "telescope"),
    "street": ("phone booth", "newspaper stand", "food truck", "statue", "bike rack"),
    "forest": ("treehouse", "totem pole", "rope swing", "scarecrow", "hunting stand"),
    "mountain_lake": ("boathouse", "gazebo", "fishing hut", "kayak rack"),
    "desert": ("water tower", "oil pump", "covered wagon", "windpump"),
    "beach": ("volleyball net", "ice cream cart", "beach bar", "kite"),
    "village": ("clock tower", "water pump", "hay wagon", "bell tower"),
    "snow": ("snowman", "sled", "igloo", "ski lift"),
}
TIMES = {
    "outdoor": ("at dawn", "in the morning", "at noon", "in the afternoon", "at sunset", "at night"),
    "room": ("in the morning light", "on a sunny afternoon", "in the evening lamplight", "late at night"),
}
MOODS = ("", "", "foggy", "misty", "clear", "overcast", "calm")
STYLES = {
    "room": ("", "", "cosy", "quiet", "modern", "old", "tidy", "cluttered", "rustic"),
    "street": ("", "", "busy", "quiet", "modern", "old", "lively"),
    "forest": ("", "", "quiet", "peaceful", "old", "wild", "shady"),
    "mountain_lake": ("", "", "calm", "peaceful", "quiet", "remote", "wild"),
    "desert": ("", "", "empty", "quiet", "remote", "abandoned", "windswept"),
    "beach": ("", "", "busy", "quiet", "peaceful", "breezy", "remote"),
    "village": ("", "", "quiet", "old", "lively", "peaceful", "rustic"),
    "snow": ("", "", "quiet", "remote", "peaceful", "frosty", "still"),
}
SCATTER_COUNTS = (("a few", 3), ("several", 5), ("many", 12), ("lots of", 20))
OBJECT_COUNTS = (("a", 1), ("a", 1), ("a", 1), ("two", 2))
PLURALS = {"bookshelf": "bookshelves", "cactus": "cacti", "small cactus": "small cacti"}
MASS_NOUNS = {"grass", "flowers", "reeds", "small rocks", "books"}
BIG_WIDTH = 6.0
RELATIONS = ("next to", "near", "in front of", "behind", "beside")
NOUN_OVERRIDES = {
    "tv": "TV",
    "cactus_small": "small cactus",
    "grass_tuft": "grass",
    "rock_small": "small rocks",
    "flowers": "flowers",
    "book_stack": "books",
}
SKIP_IN_PROMPTS = {"road", "path", "sidewalk", "lake", "dune", "rug"}


@dataclass(frozen=True)
class Prompt:
    """One generated prompt and what the grader expects to find in its world."""

    id: str
    seed: int
    world_type: str
    setting: str
    text: str
    things: list[dict]
    detailed: bool
    needs_parts: bool


def resolve_noun(item_id: str) -> str:
    """The plain English name of a library item."""
    return NOUN_OVERRIDES.get(item_id, item_id.replace("_", " "))


def resolve_pool(world_type: str, setting: str) -> list[str]:
    """The library items a prompt for this setting may name: its own list, kept to items of the world type."""
    catalog = get_catalog()
    return [i for i in SETTINGS[world_type][setting] if world_type in catalog[i]["types"] and i not in SKIP_IN_PROMPTS]


def _article(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


def _phrase(rng: random.Random, item_id: str) -> tuple[str, int | None, str]:
    """How a prompt names a library item, the count it asks for (None: any amount) and the word it uses."""
    item, noun = get_catalog()[item_id], resolve_noun(item_id)
    if noun in MASS_NOUNS:
        lead = ("some", "patches of") if noun in ("grass", "flowers") else ("some", "lots of")
        return f"{rng.choice(lead)} {noun}", None, noun
    if item["scatter"] and item["w"][1] < BIG_WIDTH:
        word, n = rng.choice(SCATTER_COUNTS)
    elif item["w"][1] >= BIG_WIDTH or item["h"][1] >= 10 or item["cat"] == "water":
        word, n = "a", 1
    else:
        word, n = rng.choice(OBJECT_COUNTS)
    if n == 1:
        return f"{_article(noun)} {noun}", 1, noun
    plural = PLURALS.get(noun) or noun + ("es" if noun.endswith(("sh", "ch", "x", "s")) else "s")
    return f"{word} {plural}", n, plural


def _cap(text: str) -> str:
    return text[0].upper() + text[1:]


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def build_prompt(seed: int, index: int, world_type: str) -> Prompt:
    """The prompt at `index` for `seed`: deterministic, independent of how many others are made."""
    rng = random.Random(f"{seed}:{index}:{world_type}")
    is_room = world_type == "room"
    setting = rng.choice(sorted(SETTINGS[world_type]))
    time = rng.choice(TIMES["room" if is_room else "outdoor"])
    descriptor = rng.choice(STYLES[world_type] if is_room or rng.random() < 0.5 else MOODS)
    if descriptor and descriptor in setting.split():
        descriptor = ""
    detailed = rng.random() < DETAILED_SHARE
    needs_parts = rng.random() < PARTS_SHARE
    nouns = rng.sample(resolve_pool(world_type, setting), rng.randint(2, 4 if needs_parts else 5))
    things = [{"use": i, "noun": resolve_noun(i)} for i in nouns]
    if needs_parts:
        name = rng.choice(OUTSIDE_LIBRARY[world_type])
        things.append({"name": name, "noun": name})
    phrases, counts = [], []
    for thing in things:
        if "use" in thing:
            phrase, n, thing["said"] = _phrase(rng, thing["use"])
        else:
            phrase, n, thing["said"] = f"{_article(thing['noun'])} {thing['noun']}", 1, thing["noun"]
        phrases.append(phrase)
        counts.append(n)
    for thing, n in zip(things, counts, strict=True):
        thing["count"] = n
    singles = [i for i, n in enumerate(counts) if n == 1]
    if detailed and singles:
        first = singles[0]
        for seq in (things, phrases, counts):
            seq.insert(0, seq.pop(first))
    described = f"{descriptor} {setting}" if descriptor else setting
    opening = described if setting in PLURAL_SETTINGS else f"{_article(described)} {described}"
    if detailed and singles and len(phrases) >= 3:
        verb = "is" if counts[1] == 1 else "are"
        nearby = f", and {_join(phrases[2:])} around them" if phrases[2:] else ""
        text = (
            f"{_cap(opening)} {time}. In the middle stands {phrases[0]}. "
            f"{_cap(phrases[1])} {verb} {rng.choice(RELATIONS)} it{nearby}."
        )
    else:
        text = f"{_cap(opening)} {time}, with {_join(phrases)}."
    return Prompt(f"{world_type}-{seed}-{index}", seed, world_type, setting, text, things, detailed, needs_parts)


def generate_prompts(seed: int, n: int, split: str = "train") -> list[Prompt]:
    """`n` prompts for `seed`, cycling through the split's world types (`train` or `held_out`)."""
    types = {"train": TRAIN_TYPES, "held_out": HELD_OUT_TYPES}[split]
    return [build_prompt(seed, i, types[i % len(types)]) for i in range(n)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--split", choices=("train", "held_out"), default="train")
    args = parser.parse_args()
    for prompt in generate_prompts(args.seed, args.n, args.split):
        sys.stdout.write(json.dumps(asdict(prompt)) + "\n")


if __name__ == "__main__":
    main()
