"""Seeded item prompt generator: one noun from 300 in 8 categories, with 0-2 modifiers or an extra.

The same seed always gives the same prompts, so the judges' fresh test is `--seed <new>`. 60 held-out nouns
(20% of each category) never appear in train prompts; each has a train sibling for the near-transfer check.
Each prompt carries what the grader needs: grid, shape, symmetry, colour family and visual distractors.

    python -m worlds.gen.item_prompts --seed 0 --n 10 --split train
"""

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass

from worlds.items.format import GRIDS

SHAPES = ("long", "tall", "flat", "round")
SPLITS = ("train", "held_out")
SAME_CATEGORY_DISTRACTORS = 4
OTHER_CATEGORY_DISTRACTORS = 5
# share of prompts with no modifier, one, two, and an extra (the extra may carry one modifier too)
MIX = (("bare", 0.40), ("one", 0.35), ("two", 0.20), ("extra", 0.05))

# category -> (name, grid, shape); grid 16 small, 24 mid, 32 big; length runs along x, so "long" is x-longest
NOUN_ROWS: dict[str, tuple[tuple[str, int, str], ...]] = {
    "vehicles": (
        ("car", 32, "long"), ("sports car", 32, "long"), ("race car", 32, "long"), ("pickup truck", 32, "long"),
        ("fire truck", 32, "long"), ("bus", 32, "long"), ("school bus", 32, "long"), ("van", 32, "long"),
        ("taxi", 32, "long"), ("police car", 32, "long"), ("ambulance", 32, "long"), ("tractor", 24, "long"),
        ("bulldozer", 24, "long"), ("excavator", 24, "long"), ("dump truck", 32, "long"), ("motorcycle", 24, "long"),
        ("bicycle", 24, "long"), ("scooter", 16, "long"), ("skateboard", 16, "long"), ("train", 32, "long"),
        ("steam locomotive", 32, "long"), ("tram", 32, "long"), ("airplane", 32, "long"), ("jet", 32, "long"),
        ("helicopter", 32, "long"), ("hot air balloon", 32, "tall"), ("blimp", 32, "long"), ("rocket", 32, "tall"),
        ("sailboat", 32, "tall"), ("rowboat", 24, "long"), ("canoe", 24, "long"), ("speedboat", 32, "long"),
        ("submarine", 32, "long"), ("tank", 32, "long"), ("go-kart", 24, "long"), ("forklift", 24, "long"),
        ("cement mixer truck", 32, "long"), ("ice cream truck", 32, "long"), ("minivan", 32, "long"),
        ("jeep", 32, "long"),
    ),
    "animals": (
        ("dog", 24, "long"), ("cat", 24, "long"), ("horse", 32, "long"), ("cow", 32, "long"), ("pig", 24, "long"),
        ("sheep", 24, "long"), ("goat", 24, "long"), ("chicken", 16, "tall"), ("duck", 16, "round"),
        ("rabbit", 16, "round"), ("mouse", 16, "long"), ("fox", 24, "long"), ("wolf", 24, "long"),
        ("bear", 32, "long"), ("lion", 32, "long"), ("tiger", 32, "long"), ("elephant", 32, "long"),
        ("giraffe", 32, "tall"), ("zebra", 32, "long"), ("hippo", 32, "long"), ("rhino", 32, "long"),
        ("camel", 32, "long"), ("kangaroo", 24, "tall"), ("monkey", 24, "tall"), ("gorilla", 32, "tall"),
        ("panda", 24, "round"), ("koala", 16, "round"), ("penguin", 16, "tall"), ("owl", 16, "tall"),
        ("eagle", 24, "long"), ("parrot", 16, "tall"), ("flamingo", 24, "tall"), ("swan", 24, "long"),
        ("frog", 16, "round"), ("turtle", 24, "flat"), ("snake", 24, "long"), ("crocodile", 32, "long"),
        ("fish", 16, "long"), ("shark", 32, "long"), ("whale", 32, "long"), ("dolphin", 32, "long"),
        ("octopus", 24, "round"), ("crab", 16, "flat"), ("snail", 16, "long"), ("butterfly", 16, "flat"),
        ("bee", 16, "round"), ("ladybug", 16, "round"), ("spider", 16, "flat"), ("deer", 32, "long"),
        ("squirrel", 16, "long"),
    ),
    "furniture": (
        ("chair", 24, "tall"), ("armchair", 24, "round"), ("sofa", 32, "long"), ("stool", 16, "tall"),
        ("bench", 24, "long"), ("table", 24, "long"), ("coffee table", 24, "flat"), ("desk", 24, "long"),
        ("bed", 32, "long"), ("bunk bed", 32, "tall"), ("wardrobe", 32, "tall"), ("bookshelf", 32, "tall"),
        ("dresser", 24, "long"), ("nightstand", 16, "tall"), ("floor lamp", 24, "tall"), ("table lamp", 16, "tall"),
        ("rocking chair", 24, "tall"), ("office chair", 24, "tall"), ("piano", 32, "long"),
        ("grand piano", 32, "long"), ("fireplace", 24, "round"), ("bathtub", 32, "long"), ("toilet", 16, "tall"),
        ("sink", 16, "round"), ("fridge", 32, "tall"), ("stove", 24, "round"), ("washing machine", 24, "round"),
        ("television", 24, "long"), ("crib", 24, "long"), ("high chair", 24, "tall"), ("coat rack", 24, "tall"),
        ("rug", 24, "flat"), ("grandfather clock", 32, "tall"), ("picnic table", 32, "long"),
        ("bean bag", 16, "round"),
    ),
    "nature": (
        ("oak tree", 32, "tall"), ("pine tree", 32, "tall"), ("palm tree", 32, "tall"), ("birch tree", 32, "tall"),
        ("apple tree", 32, "tall"), ("willow tree", 32, "round"), ("bonsai tree", 16, "round"),
        ("cactus", 24, "tall"), ("bush", 16, "round"), ("flower", 16, "tall"), ("sunflower", 24, "tall"),
        ("rose", 16, "tall"), ("tulip", 16, "tall"), ("potted plant", 16, "tall"), ("mushroom", 16, "round"),
        ("rock", 16, "round"), ("boulder", 24, "round"), ("tree stump", 16, "flat"), ("log", 24, "long"),
        ("coral", 16, "round"), ("seashell", 16, "round"), ("pinecone", 16, "tall"), ("leaf", 16, "flat"),
        ("cloud", 24, "long"), ("volcano", 32, "flat"), ("mountain", 32, "flat"), ("haystack", 24, "round"),
        ("fern", 16, "round"), ("bamboo", 24, "tall"), ("lily pad", 16, "flat"),
    ),
    "buildings": (
        ("house", 32, "long"), ("cottage", 32, "long"), ("cabin", 32, "long"), ("barn", 32, "long"),
        ("castle", 32, "round"), ("tower", 32, "tall"), ("lighthouse", 32, "tall"), ("windmill", 32, "tall"),
        ("church", 32, "tall"), ("skyscraper", 32, "tall"), ("apartment building", 32, "tall"),
        ("shop", 24, "round"), ("cafe", 24, "round"), ("school", 32, "long"), ("hospital", 32, "long"),
        ("fire station", 32, "long"), ("gas station", 32, "long"), ("garage", 24, "long"), ("shed", 24, "round"),
        ("doghouse", 16, "round"), ("birdhouse", 16, "tall"), ("treehouse", 32, "tall"), ("tent", 24, "long"),
        ("igloo", 24, "round"), ("pagoda", 32, "tall"), ("pyramid", 32, "flat"), ("temple", 32, "long"),
        ("well", 16, "round"), ("gazebo", 24, "round"), ("bridge", 32, "long"), ("water tower", 32, "tall"),
        ("clock tower", 32, "tall"), ("greenhouse", 32, "long"), ("factory", 32, "long"), ("hut", 24, "round"),
    ),
    "objects": (
        ("mug", 16, "round"), ("teapot", 16, "round"), ("kettle", 16, "round"), ("bottle", 16, "tall"),
        ("vase", 16, "tall"), ("bucket", 16, "round"), ("watering can", 16, "round"), ("hammer", 16, "long"),
        ("axe", 16, "long"), ("shovel", 24, "long"), ("rake", 24, "long"), ("saw", 16, "long"),
        ("wrench", 16, "long"), ("screwdriver", 16, "long"), ("pickaxe", 16, "long"), ("key", 16, "long"),
        ("padlock", 16, "tall"), ("scissors", 16, "long"), ("umbrella", 24, "round"), ("backpack", 16, "tall"),
        ("suitcase", 16, "round"), ("guitar", 24, "long"), ("violin", 16, "long"), ("drum", 16, "round"),
        ("trumpet", 16, "long"), ("camera", 16, "round"), ("phone", 16, "flat"), ("laptop", 16, "flat"),
        ("headphones", 16, "round"), ("alarm clock", 16, "round"), ("lantern", 16, "tall"), ("candle", 16, "tall"),
        ("light bulb", 16, "tall"), ("globe", 16, "round"), ("telescope", 24, "long"), ("microscope", 16, "tall"),
        ("book", 16, "flat"), ("pencil", 16, "long"), ("paintbrush", 16, "long"), ("basketball", 16, "round"),
        ("soccer ball", 16, "round"), ("baseball bat", 16, "long"), ("tennis racket", 16, "long"),
        ("trophy", 16, "tall"), ("anchor", 24, "tall"), ("barrel", 16, "tall"), ("crate", 16, "round"),
        ("mailbox", 16, "tall"), ("fire hydrant", 16, "tall"), ("traffic cone", 16, "tall"),
    ),
    "food": (
        ("apple", 16, "round"), ("banana", 16, "long"), ("orange", 16, "round"), ("pear", 16, "tall"),
        ("strawberry", 16, "round"), ("cherry", 16, "round"), ("watermelon", 24, "long"), ("pineapple", 16, "tall"),
        ("bunch of grapes", 16, "tall"), ("lemon", 16, "round"), ("carrot", 16, "long"), ("bell pepper", 16, "round"),
        ("corn cob", 16, "long"), ("pumpkin", 24, "round"), ("tomato", 16, "round"), ("eggplant", 16, "long"),
        ("burger", 16, "round"), ("hot dog", 16, "long"), ("pizza", 24, "flat"), ("sandwich", 16, "flat"),
        ("taco", 16, "long"), ("donut", 16, "flat"), ("cupcake", 16, "tall"), ("cake", 24, "round"),
        ("ice cream cone", 16, "tall"), ("popsicle", 16, "tall"), ("cookie", 16, "flat"), ("croissant", 16, "long"),
        ("bread loaf", 16, "long"), ("egg", 16, "tall"),
    ),
    "fantasy": (
        ("dragon", 32, "long"), ("unicorn", 32, "long"), ("robot", 24, "tall"), ("teddy bear", 16, "tall"),
        ("rocking horse", 24, "long"), ("wizard hat", 16, "tall"), ("magic wand", 16, "long"), ("sword", 24, "long"),
        ("shield", 16, "round"), ("crown", 16, "round"), ("throne", 24, "tall"), ("treasure chest", 16, "long"),
        ("spaceship", 32, "long"), ("flying saucer", 24, "flat"), ("ghost", 16, "tall"), ("snowman", 24, "tall"),
        ("gingerbread house", 24, "round"), ("spinning top", 16, "round"), ("kite", 24, "tall"),
        ("pirate ship", 32, "long"), ("mermaid", 24, "tall"), ("knight", 24, "tall"), ("magic lamp", 16, "long"),
        ("crystal ball", 16, "round"), ("cauldron", 16, "round"), ("mushroom house", 24, "tall"),
        ("dinosaur", 32, "long"), ("toy soldier", 16, "tall"), ("dollhouse", 24, "round"), ("rubber duck", 16, "round"),
    ),
}  # fmt: skip
CATEGORIES = tuple(NOUN_ROWS)
# things with no left-right or front-back mirror plane
ASYMMETRIC = frozenset(
    {"excavator", "forklift", "snail", "grand piano", "palm tree", "bonsai tree", "rock", "boulder", "coral",
     "cloud", "seashell", "willow tree"}
)  # fmt: skip
# things that may float with nothing under them
AIRBORNE = frozenset(
    {"hot air balloon", "blimp", "fish", "shark", "whale", "dolphin", "butterfly", "bee", "cloud", "flying saucer",
     "ghost", "kite"}
)  # fmt: skip
# held-out noun -> its train sibling: 20% of each category
HELD_OUT_SIBLINGS: dict[str, str] = {
    "minivan": "van", "jeep": "car", "tram": "train", "ambulance": "fire truck", "go-kart": "race car",
    "canoe": "rowboat", "jet": "airplane", "cement mixer truck": "dump truck",
    "wolf": "dog", "tiger": "lion", "zebra": "horse", "goat": "sheep", "rhino": "hippo", "koala": "panda",
    "swan": "duck", "dolphin": "shark", "squirrel": "mouse", "owl": "parrot",
    "bunk bed": "bed", "rocking chair": "chair", "nightstand": "dresser", "grand piano": "piano",
    "washing machine": "stove", "picnic table": "table", "bean bag": "armchair",
    "birch tree": "oak tree", "willow tree": "apple tree", "tulip": "rose", "boulder": "rock", "fern": "bush",
    "mountain": "volcano",
    "cottage": "house", "hospital": "school", "pagoda": "temple", "clock tower": "tower", "gazebo": "shed",
    "hut": "cabin", "igloo": "tent",
    "kettle": "teapot", "axe": "hammer", "rake": "shovel", "wrench": "screwdriver", "violin": "guitar",
    "laptop": "phone", "candle": "lantern", "microscope": "telescope", "soccer ball": "basketball",
    "tennis racket": "baseball bat",
    "pear": "apple", "cherry": "strawberry", "lemon": "orange", "eggplant": "carrot", "hot dog": "sandwich",
    "cupcake": "cake",
    "unicorn": "rocking horse", "spaceship": "flying saucer", "crown": "wizard hat", "cauldron": "crystal ball",
    "dollhouse": "gingerbread house", "knight": "toy soldier",
}  # fmt: skip

COLOUR_CATEGORIES = ("vehicles", "furniture", "buildings", "objects", "fantasy")
# colour word -> PALETTE family, or the families it covers: any wood reads as brown and any brown as wood
COLOURS = {
    "red": "red", "orange": "orange", "yellow": "yellow", "green": "green", "blue": "blue", "purple": "purple",
    "pink": "pink", "white": "white", "black": "black", "gray": "gray", "brown": ["brown", "wood"],
    "silver": "metal",
}  # fmt: skip
MATERIALS = {"wooden": ["wood", "brown"], "stone": "gray", "golden": "gold", "metal": "metal", "glass": "glass"}
# style word -> categories it reads naturally on
STYLES = {
    "toy": CATEGORIES,
    "chunky": CATEGORIES,
    "sleek": COLOUR_CATEGORIES,
    "old": tuple(c for c in CATEGORIES if c != "food"),
    "cute": CATEGORIES,
}
SIZES = {"tiny": -1, "small": -1, "big": 1}
EXTRAS = {
    "on a floating island": CATEGORIES,
    "with snow on top": tuple(c for c in CATEGORIES if c != "food"),
}
# adjective order in the phrase: opinion, size, age, colour, material, then "toy" as a noun adjunct
_WORD_ORDER = ("cute", "chunky", "sleek", "tiny", "small", "big", "old", *COLOURS, *MATERIALS, "toy")


@dataclass(frozen=True)
class Noun:
    """One thing an item prompt can name, and the facts the grader checks it against."""

    name: str
    category: str
    grid: int
    shape: str
    symmetric: bool
    airborne: bool


@dataclass(frozen=True)
class ItemPrompt:
    """One generated item prompt and what the grader expects of the item."""

    id: str
    seed: int
    split: str
    text: str
    noun: str
    category: str
    grid: int
    shape: str
    symmetric: bool
    airborne: bool
    colour_family: str | list[str] | None
    modifiers: list[dict]
    distractors: list[str]


NOUNS: tuple[Noun, ...] = tuple(
    Noun(name, category, grid, shape, name not in ASYMMETRIC, name in AIRBORNE)
    for category, rows in NOUN_ROWS.items()
    for name, grid, shape in rows
)
NOUNS_BY_NAME = {n.name: n for n in NOUNS}


def resolve_split_nouns(split: str, category: str | None = None) -> list[Noun]:
    """The nouns a split draws from (train never names a held-out noun), optionally kept to one category."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    held = split == "held_out"
    return [n for n in NOUNS if (n.name in HELD_OUT_SIBLINGS) == held and category in (None, n.category)]


def _modifier_options(noun: Noun) -> dict[str, list[str]]:
    """Modifier kind -> the words that fit this noun; a word already in its name is left out ("toy soldier")."""
    in_name = set(noun.name.split())
    options = {
        "colour": list(COLOURS) if noun.category in COLOUR_CATEGORIES else [],
        "material": list(MATERIALS) if noun.category in COLOUR_CATEGORIES else [],
        "style": [w for w, cats in STYLES.items() if noun.category in cats],
        "size": list(SIZES),
    }
    return {kind: [w for w in words if w not in in_name] for kind, words in options.items() if words}


def _pick_modifiers(rng: random.Random, noun: Noun, count: int) -> list[dict]:
    """`count` modifiers of different kinds; colour and material never together, since both set the family."""
    options = _modifier_options(noun)
    kinds = sorted(options)
    rng.shuffle(kinds)
    picked: list[dict] = []
    for kind in kinds:
        if len(picked) == count:
            break
        if {kind, *(m["kind"] for m in picked)} >= {"colour", "material"}:
            continue
        picked.append({"kind": kind, "word": rng.choice(options[kind])})
    return picked


def _article(phrase: str) -> str:
    vowel_sound = phrase[0] in "aeiou" and not phrase.startswith(("uni", "use", "eu", "one"))
    return "an" if vowel_sound else "a"


def _phrase(noun: Noun, modifiers: list[dict]) -> str:
    words = sorted((m["word"] for m in modifiers if m["kind"] != "extra"), key=_WORD_ORDER.index)
    head = " ".join([*words, noun.name])
    extras = [m["word"] for m in modifiers if m["kind"] == "extra"]
    return " ".join([_article(head), head, *extras])


def _distractors(rng: random.Random, noun: Noun, split: str) -> list[str]:
    """Same- and other-category nouns for a visual check; never the truth or its sibling pair."""
    pool = NOUNS if split == "held_out" else resolve_split_nouns("train")
    related = {noun.name, HELD_OUT_SIBLINGS.get(noun.name)} | {
        h for h, s in HELD_OUT_SIBLINGS.items() if s == noun.name
    }
    same = sorted(n.name for n in pool if n.category == noun.category and n.name not in related)
    other = sorted(n.name for n in pool if n.category != noun.category)
    return rng.sample(same, SAME_CATEGORY_DISTRACTORS) + rng.sample(other, OTHER_CATEGORY_DISTRACTORS)


def build_item_prompt(seed: int, index: int, split: str = "train") -> ItemPrompt:
    """The prompt at `index` for `seed` and `split`: deterministic, independent of how many others are made."""
    rng = random.Random(f"{seed}:{split}:{index}")
    category = CATEGORIES[index % len(CATEGORIES)]
    noun = rng.choice(resolve_split_nouns(split, category))
    mix = rng.choices([m for m, _ in MIX], weights=[w for _, w in MIX])[0]
    count = {"bare": 0, "one": 1, "two": 2, "extra": rng.randint(0, 1)}[mix]
    modifiers = _pick_modifiers(rng, noun, count)
    if mix == "extra":
        modifiers.append({"kind": "extra", "word": rng.choice([e for e, cats in EXTRAS.items() if category in cats])})
    words = {m["kind"]: m["word"] for m in modifiers}
    grid_step = GRIDS.index(noun.grid) + SIZES.get(words.get("size", ""), 0)
    family = COLOURS.get(words.get("colour", "")) or MATERIALS.get(words.get("material", ""))
    return ItemPrompt(
        id=f"item-{seed}-{split}-{index}",
        seed=seed,
        split=split,
        text=_phrase(noun, modifiers),
        noun=noun.name,
        category=category,
        grid=GRIDS[min(max(grid_step, 0), len(GRIDS) - 1)],
        shape=noun.shape,
        symmetric=noun.symmetric,
        airborne=noun.airborne or words.get("extra") == "on a floating island",
        colour_family=family,
        modifiers=modifiers,
        distractors=_distractors(rng, noun, split),
    )


def generate_item_prompts(seed: int, n: int, split: str = "train") -> list[ItemPrompt]:
    """`n` prompts for `seed`, cycling through the categories (`train` or `held_out` nouns)."""
    return [build_item_prompt(seed, i, split) for i in range(n)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--split", choices=SPLITS, default="train")
    args = parser.parse_args()
    for prompt in generate_item_prompts(args.seed, args.n, args.split):
        sys.stdout.write(json.dumps(asdict(prompt)) + "\n")


if __name__ == "__main__":
    main()
