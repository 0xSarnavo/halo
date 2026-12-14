"""Uploads the item datasets from $ITEMS_DATA to PRIVATE HuggingFace datasets in the team org halo-private.

The token is HF_TOKEN, from the environment or the repo's .env; it is never printed. From the repo root:
    uv run -q --no-project --python 3.12 --with huggingface_hub python -m pipeline.ops.hf_upload [probe|csv|mini|mini-loop|trellis]
Data files only: no review pages, logs or renders. Nothing is made public here.
"""

import os
import sys

from huggingface_hub import HfApi
from worlds.gen.teach import read_env_file

from pipeline.paths import DATA, ENV_FILE

USER = "halo-private"  # the team org (Dec 8); datasets stay private
COMMON = """
This dataset is for the **White Circle Halo Competition** (post-training track, model `thinkingmachines/Inkling-2-Mini`). It is private while the competition runs.

**Task:** text prompt in, one 3D item out, written as `item.v1` shape commands (box, sphere, cylinder, cone, wedge, line on a 16/24/32 voxel grid, 24 named colours), which code voxelizes and draws low-poly. Every row names its maker in `teacher` (`provider`, exact `model`).

**Claude rows are comparison only:** rows made by Claude (Opus, Sonnet, Haiku) carry `comparison_only: true` and are never training data. Claude models act only as blind judges of other makers' items.
"""
SETS = {
    "probe": {
        "repo": f"{USER}/item-probe",
        "folder": DATA / "item-probe",
        "allow": ["prompts.json", "prompts-*.json", "*/rows.jsonl", "*/failed.jsonl", "*/COMPARISON_ONLY.txt",
                  "gen3d-blip3d/README.txt", "gen3d-blip3d/png/*.png", "gen3d-blip3d/glb/*.glb"],
        "card": """# item-probe

A probe set of 300 prompts (100 objects from our prompt generator, 81 terrain ground tiles, 106 terrain items, 13 more objects), each written by many makers so they can be compared head to head. Checker repairs only (no critic).

**Files:** `prompts.json` (the 300 prompts); one folder per maker with `rows.jsonl` (one row per prompt: `item`, `tokens`, `teacher`, `comparison_only`, `rounds`, `notes`); `failed.jsonl` holds first failed attempts that were retried. `gen3d-blip3d/` holds a 3D-generator reference (TRELLIS-text-xlarge, MIT, meshes turned into blocks, `cells` instead of commands; comparison only).

**Makers:** Mistral Large 4 (`mistral-large-4-0`), Muse Spark 1.3 (`muse-spark-1.3`), GPT-6 Sol and Luna (Codex), Qwen4-Max, Qwen3.8-27B, GLM-5.4, DeepSeek-V4-Pro (OpenRouter/Nebius), Inkling 2 Mini and Small (Inkling 2 Mini rows are the untrained baseline), Claude Opus/Sonnet/Haiku (comparison only), TRELLIS (reference).
""",
    },
    "csv": {
        "repo": f"{USER}/item-csv-rebuild",
        "folder": DATA / "csv-rebuild",
        "allow": ["prompts.jsonl", "final.jsonl", "groups.jsonl", "pairs.jsonl", "dropped.jsonl", "weak.txt",
                  "gates-*.json", "report.json", "recheck.json", "judge-*.jsonl", "cand/*/rows.jsonl", "cand/*/failed.jsonl",
                  "backup-before-fill/*.jsonl"],
        "card": """# item-csv-rebuild

2,000 prompts from the lead's own CSV dataset (prompts written by the lead and non-Claude models; 1,999 unique plus one repeat re-added on purpose), each rebuilt from scratch by our makers: Mistral Large 4 x4 (via Mistral Vibe, API fallback; 2,000 each), Muse Spark 1.3 (1,999: Meta's API refuses one prompt on content policy) and GPT-6 Luna (628); every candidate passed the item.v1 checker; Claude Opus judged every candidate blind from renders (score 1-5, problems, pick) and never fed anything back to a maker; a small fix pass used Muse Spark as the critic.

**Files:** `prompts.jsonl`; `final.jsonl` (the kept item per prompt: 2,000 rows, judge score, pick details, `source.prompt_credit`); `groups.jsonl` (all scored candidates per prompt, for offline GRPO: 10,720 completions); `pairs.jsonl` (better/worse pair per prompt, `gap`, `clear`: 1,996 pairs, 1,132 clear); `cand/<run>/rows.jsonl` and `failed.jsonl` (raw candidate rows and failed tries); `judge-*.jsonl` (judge passes; `judge-opus-fill.jsonl` re-judged every candidate of the prompts that got new Muse items on Dec 7, later files win); `backup-before-fill/` (the pick before that re-judge); `gates-*.json` (quality gates per wave).

**Kept items (Dec 7, after the Muse fill):** by maker Mistral Large 4 1,368, Muse Spark 1.3 521, GPT-6 Luna 111; Claude Opus judge scores 5: 202, 4: 1,709, 3: 89. Opus's words (`judge.problems`, `looks_like`) are metadata only and must be stripped from any training file.
""",
    },
    "mini": {
        "repo": f"{USER}/item-mini-sol",
        "folder": DATA / "csv-mini2",
        "allow": ["one-shot-*/rows.jsonl", "one-shot-*/failed.jsonl", "review.jsonl", "review-single.jsonl",
                  "rebuild.jsonl", "rebuild-failed.jsonl", "rebuild-single.jsonl", "rebuild-gaveup.txt"],
        "card": """# item-mini-sol

Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`, the student BEFORE training, served on Modal with vLLM) on the 2,000 prompts of `item-csv-rebuild`, in three phases:
1. `one-shot-1/`, `one-shot-2/`: one shot each, no repairs; failed tries are made again until valid (2,000 + 2,000 valid), every failed try kept in `failed.jsonl` (full text and `fail_code` from Dec 7, 16:27; earlier ones were cut to their last 2,000 characters).
2. `review.jsonl`: GPT-6 Sol (via Codex) sees both one-shots (render sheet + commands), scores both 1-5, picks the better one and lists every fix by command. `review-single.jsonl`: early reviews that saw only one item (kept, redone).
3. `rebuild.jsonl`: Mini rebuilds the picked one-shot once from Sol's fixes, failed rebuilds retried until valid (`rebuild-failed.jsonl` keeps every failed try; `rebuild-gaveup.txt` lists prompts set aside after 10 passes).
Still filling in: reviews are limited by the Codex subscription.
""",
        "path": "",
    },
    "mini-loop": {
        "repo": f"{USER}/item-mini-sol",
        "folder": DATA / "csv-mini",
        "allow": ["run-*/rows.jsonl", "run-*/failed.jsonl", "README.txt"],
        "path": "first-loop",
    },
    "trellis": {
        "repo": f"{USER}/item-trellis-csv",
        "folder": DATA / "csv-rebuild" / "gen3d-trellis",
        "allow": ["rows.jsonl", "README.txt", "batch-*.json", "png/*.png", "glb/*.glb", "sample_contact_sheet.png"],
        "card": """# item-trellis-csv

COMPARISON ONLY, never training data. TRELLIS-text-xlarge (microsoft/TRELLIS, MIT) on the 2,000 prompts of `item-csv-rebuild`, run on Modal (L40S), seed 0 (5 prompts needed seed 1, noted per row). Each mesh is turned into blocks on the prompt's grid (`rows.jsonl`: `cells`, no commands); `glb/` holds TRELLIS's own meshes, `png/` the block renders. `README.txt` has the run log and costs.
""",
    },
}


def token() -> str:
    """HF_TOKEN from the environment, else from the repo's .env."""
    if ENV_FILE.exists():
        read_env_file(ENV_FILE)
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is not set: add it to the repo's .env or the environment")
    return os.environ["HF_TOKEN"]


def upload(name: str) -> None:
    spec = SETS[name]
    api = HfApi(token=token())
    api.create_repo(spec["repo"], repo_type="dataset", private=True, exist_ok=True)
    if "card" in spec:
        api.upload_file(path_or_fileobj=(spec["card"] + COMMON).encode(), path_in_repo="README.md",
                        repo_id=spec["repo"], repo_type="dataset", commit_message="Dataset card")
    api.upload_folder(folder_path=str(spec["folder"]), path_in_repo=spec.get("path") or None, repo_id=spec["repo"],
                      repo_type="dataset", allow_patterns=spec["allow"], commit_message=f"Upload {name} data")
    info = api.repo_info(spec["repo"], repo_type="dataset", files_metadata=True)
    size = sum((f.size or 0) for f in info.siblings) / 1e6
    print(f"{spec['repo']}: private={info.private}, {len(info.siblings)} files, {size:.0f} MB")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["probe", "csv", "mini", "mini-loop", "trellis"]:
        upload(name)
