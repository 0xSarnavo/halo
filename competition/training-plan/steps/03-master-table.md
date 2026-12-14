# Step 03 (Stage 1): the master table

**Goal.** One file that lists every item and every failed try we hold, with who made it, how it scored and how long it is. Every training file is built from it by code. No row is edited by hand.
**Output:** `$ITEMS_DATA/training-data-plan/data/master.jsonl` (one JSON object per line).
**Scripts needed:** S1 `blocklist.py`, S2 `build_master.py`, S3 `recheck_failed.py`, S11 `item_jobs.py::tokens` (`scripts-to-write.md`).

## 1. Inputs (all exist today, counts measured)

| Set | File | Rows | Notes |
|---|---|---|---|
| CSV candidates | `$ITEMS_DATA/csv-rebuild/cand/{mistral-1..4, meta-1, luna-1a, luna-1b, luna-1c, fix-codex, fix-meta, fix-mistral, fix-vibe}/rows.jsonl` | 2,000 x 4, 1,614, 629, 94 | One row per prompt and maker |
| CSV judge scores | `$ITEMS_DATA/csv-rebuild/judge-opus*.jsonl` (later files win), as `pick_and_pairs.py` reads them | 2,000 and re-judges | Read `score` only |
| CSV prompts | `$ITEMS_DATA/csv-rebuild/prompts.jsonl` | 2,000 | `id`, `text`, `grid`, `airborne`, `flags` |
| Probe prompts | `$ITEMS_DATA/item-probe/prompts.json` | 300 | Generator fields (`noun`, `category`, `shape`, ...) |
| Probe items | `$ITEMS_DATA/item-probe/{mistral, meta, codex, codex-luna, glm-5.4, deepseek-v4-pro, qwen3.8-27b, qwen4-max, inkling-mini, inkling-small}/rows.jsonl` | 300 each, Qwen4-Max 245 | |
| Probe judge scores | `$ITEMS_DATA/item-probe/judge/judge-opus-a.jsonl`, `-b.jsonl` (step 02, T6) | 113 each | |
| Probe comparison | `$ITEMS_DATA/item-probe/comparison-{opus,sonnet,haiku}/rows.jsonl` | 900 | Claude-made rows: trainable (Dec 8 lead decision), `teacher_model` names the exact Claude model, `comparison_only: false` |
| Comparison only | `$ITEMS_DATA/item-probe/gen3d-blip3d` | 300 | TRELLIS: stays `comparison_only: true`, `use: none` |
| External datasets | `$ITEMS_DATA/scrape/02-datasets/downloads/...` (allowed list in `datasets.jsonl`) | see step 04, task 4.6 | Converted to `item.v1` by code, `set: ext`, `source` + `license` filled; judge/structure fields stay null until judging |
| Mini one-shots | `$ITEMS_DATA/csv-mini2/one-shot-{1,2}/rows.jsonl` | 2,000 each | Maker = `thinkingmachines/Inkling-2-Mini` |
| Mini failed tries | `$ITEMS_DATA/csv-mini2/one-shot-{1,2}/failed.jsonl` | 646 and 651 rows, 1,297 tries | Each row holds `rounds`, each round a `reply` |
| Sol reviews | `$ITEMS_DATA/csv-mini2/review.jsonl` | 540 | Read `scores` and `pick` only, never `fixes` or `looks_like` |
| Mini rebuilds | `$ITEMS_DATA/csv-mini2/rebuild.jsonl` | 532 | Not scored. `use: none` for now |
| New items | `$ITEMS_DATA/gen-rebuild/cand/*/rows.jsonl` and `$ITEMS_DATA/gen-rebuild/judge-opus.jsonl` (step 04) | about 7,300 [U] | Added when they land |
| Replay rows | `TDP/data/replay.jsonl` (step 06) | about 300 | |

## 2. Fields of one line

| Field | Type | Meaning |
|---|---|---|
| `row_id` | text | `<set>:<prompt id>:<candidate>`, for example `csv:csv-2450:m2`. Unique |
| `set` | text | `csv`, `probe`, `gen`, `csvnoun`, `mini`, `mini_failed`, `replay` |
| `source_file`, `source_line` | text, number | Where the line came from |
| `prompt_id`, `prompt_text`, `grid`, `airborne` | text, text, number, true/false | The request |
| `prompt_style` | text | `generator`, `csv_noun_short`, `csv_long`, `terrain`, `replay` |
| `noun`, `category`, `shape`, `symmetric`, `colour_family` | from the generator, or null | Null for CSV prompts |
| `prompt_credit` | text | Who wrote the prompt: `generator code`, `the lead's own CSV dataset, prompts by the lead and non-Claude models`, `generator code from a CSV noun named by mistral-large-4-0` |
| `item` | object | The maker's `item.v1` JSON, values untouched. Null for a failed try |
| `reply_text` | text | Failed tries only: the raw reply |
| `parts_line` | text | The maker's own `notes`, starting with `Parts:` |
| `maker_thinking` | text | The maker's raw thinking where saved. Stays in this table |
| `n_commands` | number | |
| `teacher_provider`, `teacher_model`, `teacher_route` | text | For example `vibe`, `mistral-large-4-0`, `vibe` |
| `critic_model` | text or null | A non-Claude critic (`muse-spark-1.3`), or null |
| `comparison_only` | true/false | True only for TRELLIS / gen3d rows; Claude-made rows are `false` and trainable (Dec 8) |
| `valid`, `fail_code` | true/false, text or null | From `grade_item` and `resolve_failure` (`worlds/items/checks.py`) |
| `structure`, `warnings` | number | `composite_structure` and the warning count |
| `judge_model`, `judge_score`, `judge_picture` | text, number or null, text | `claude-opus-5-5` or `gpt-6-sol`, 1 to 5, the picture style (`level0` for the CSV rebuild, `level3` for new judging). **Numbers only** |
| `tok_prompt`, `tok_thinking`, `tok_answer` | number | Counted with Mini's tokenizer (task 3.3) |
| `held_out_hit` | list | Each entry `{"word": ..., "field": ...}`. Empty when clean |
| `example_copy` | number | Highest voxel overlap with any of the 12 files in `worlds/items/examples/` |
| `flags` | list | `hard_for_grid`, `over_token_cap`, ... |
| `split`, `use`, `exclude_reason` | text | Filled in step 05 (`split` is `train` or `excluded`) |

Example line (a real probe row, shortened):
```json
{"row_id": "probe:item-7-train-0:mistral", "set": "probe", "source_file": "$ITEMS_DATA/item-probe/mistral/rows.jsonl", "source_line": 1, "prompt_id": "item-7-train-0", "prompt_text": "a scooter", "grid": 16, "airborne": false, "prompt_style": "generator", "noun": "scooter", "category": "vehicles", "shape": "long", "symmetric": true, "colour_family": null, "prompt_credit": "generator code", "item": {"version": "item.v1", "grid": 16, "name": "scooter", "commands": ["..."]}, "parts_line": "Parts: rear wheel, rear hub, front wheel, front hub, deck, grip tape, stem, handlebar, grip left, grip right", "maker_thinking": "...", "n_commands": 10, "teacher_provider": "mistral", "teacher_model": "mistral-large-4-0", "teacher_route": "api", "critic_model": null, "comparison_only": false, "valid": true, "fail_code": null, "structure": 0.916, "warnings": 0, "judge_model": null, "judge_score": null, "judge_picture": null, "tok_prompt": null, "tok_thinking": null, "tok_answer": null, "held_out_hit": [], "example_copy": 0.0, "flags": [], "split": null, "use": null, "exclude_reason": null}
```

## 3. Tasks

### 3.1 Re-check the failed tries (agent, 10 minutes, no model call)
- Why: 1,297 failed tries, only 199 with a saved `fail_code`. The rest were saved cut to their last 2,000 characters. About 410 of them are shorter than that, so nothing was cut and the checker can grade them again [M].
- Command: `cd "$REPO" && uv run -q --no-project --python 3.12 --with numpy python -m worlds.data.recheck_failed --in $ITEMS_DATA/csv-mini2/one-shot-1/failed.jsonl --in $ITEMS_DATA/csv-mini2/one-shot-2/failed.jsonl --out $ITEMS_DATA/training-data-plan/data/mini-failed.jsonl`
- Done check: the script prints counts by code. Expect about 600 usable rows (199 + about 410), and `empty` and `parse` listed apart. `wc -l` of the output is over 500.
- If the count is far lower: the cut replies were longer than thought. Report the number. Step 08 still runs with fewer pairs.

### 3.2 Build the table (agent, 10 minutes)
- Command: `cd "$REPO" && uv run -q --no-project --python 3.12 --with numpy python -m worlds.data.build_master --runs $ITEMS_DATA --out $ITEMS_DATA/training-data-plan/data/master.jsonl`
- Done checks:
  1. `python3 -c "import json;R=[json.loads(l) for l in open('$ITEMS_DATA/training-data-plan/data/master.jsonl')];import collections;print(len(R),collections.Counter(r['set'] for r in R))"`. Expect at least: `csv` 10,337 (8,000 + 1,614 + 629 + 94), `probe` 2,945 training-maker rows plus 1,200 comparison rows, `mini` 4,000, `mini_failed` over 500.
  2. No Claude words: `grep -c '"problems"\|"looks_like"\|"fixes"' <master.jsonl>` prints `0`.
  3. Provenance on every row: the script exits non-zero if a trainable row has no `teacher_model` (Claude makers included — Dec 8 they are named, not fenced), or if a `comparison_only` row is anything but TRELLIS/gen3d. `judge_score`, `structure` etc. stay null on unjudged rows and are filled by the judging pass, not here.
- If a count is off: the script prints per-file counts. Compare with the table in section 1.

### 3.3 Count tokens with Mini's tokenizer (Modal CPU job, 10 minutes, cents)
```bash
cd "$REPO"
modal volume put --force halo-runs $ITEMS_DATA/training-data-plan/data/master.jsonl data/item-v1/master.jsonl
modal run pipeline/modal_jobs/item_jobs.py::tokens --path /mnt/halo/data/item-v1/master.jsonl
modal volume get --force halo-runs data/item-v1/master.jsonl $ITEMS_DATA/training-data-plan/data/
```
- The job fills `tok_prompt` (system text + user turn, rendered through the chat template), `tok_answer` (the item in the layout of step 06) and `tok_thinking` (the Parts line, and the maker's thinking for Mini rows).
- Done check: `python3 -c "import json;R=[json.loads(l) for l in open('$ITEMS_DATA/training-data-plan/data/master.jsonl')];t=sorted(r['tok_answer'] for r in R if r['tok_answer']);print(len(t),t[len(t)//2],t[int(.9*len(t))],max(r['tok_prompt'] for r in R if r['tok_prompt']))"` prints four numbers. Expect a median answer near 750 to 900 and a prompt near 1,100 [U, my estimate at 2.5 characters per token].
- Write the four numbers into `TDP/data/token-facts.json`.

### 3.4 Scan for held-out nouns and example copies (agent, 5 minutes)
- `build_master.py` calls `blocklist.find_held_out` on `prompt_text`, `item.name`, every `part`, `parts_line`, and `maker_thinking`.
- Done check: `python3 -m worlds.data.blocklist --report $ITEMS_DATA/training-data-plan/data/master.jsonl` prints hits by word and by field. Expect about 187 of the 2,000 kept CSV items hit, 159 of them by `crown` as a part label [M, with the bare 60 nouns]. More once near names are added.
- `example_copy` of 0.8 or more marks an item that copies one of the 12 example items. Those 12 files have no maker recorded and came with the Claude Code build, so a copy must not train.

## 4. Stop and ask

- Done check 2 or 3 of task 3.2 fails.
- More than 15% of kept rows are hit by the held-out scan (the blocklist is probably too wide).

| Task | Owner | Time | Cost |
|---|---|---|---|
| 3.1, 3.2, 3.4 | Agent (Opus builds, Fable reviews) | 2 to 3 h to write and test, 30 min to run | 0 |
| 3.3 | Agent | 10 min | cents |

Links: `worlds/items/checks.py`, `worlds/items/format.py` (`parse_item`, `check_item_voxels`), `pipeline/csv_rebuild/pick_and_pairs.py` (how judge files are read), `pipeline/ops/hf_upload.py`.
