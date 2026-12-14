# Scripts that do not exist yet

Each entry is enough to build the script from. None exists today.
Build order: **Stage 0 needs** E2 (the engine switch, first of all), E3, S11, S15, S14, and S7 with `--limit` (so S1 too). **Stage 1 needs** S1, S4, S5, S2, S3, S6, S7, S8, S12. **Stage 2 needs** S10. **Stage 4 needs** S16 only if a Stage 3 adapter is kept. E1 and S13 only on the lead's word.

**Shared rules for all of them**
- Location: Python under `$REPO/worlds/data/` (new package, add an empty `__init__.py`), Modal jobs under `pipeline/modal_jobs/`. Tests under `worlds/tests/test_data_<name>.py`.
- Run from the repo root as `uv run -q --no-project --python 3.12 --with numpy python -m worlds.data.<name> ...`. Tests: `uv run -q --no-project --python 3.12 --with numpy --with pytest python -m pytest worlds/tests/test_data_<name>.py -q` [U: the repo has 212 tests but no written test command; this is the natural one, check it on the first run].
- Standard library and numpy only, plus what `worlds/` already imports. No network unless stated.
- **No script writes or changes row content.** They read, filter, copy and re-lay-out. Anything that would need new words stops with an error.
- Every script refuses (exit code 2, a clear message) any row whose **critic** names `claude` or `anthropic`. A row whose **maker** names a Claude model is allowed since the lead's Dec 8 decision (`competition/DECISIONS.md`): it must keep `teacher_model` naming the exact model and `comparison_only: false`; only TRELLIS / gen3d rows stay fenced. Reuse `is_claude` in `pipeline/csv_rebuild/pick_and_pairs.py`.
- No script ever reads `problems`, `looks_like`, `fixes` or any other judge or critic text. Only `score` or `scores`.
- Halo's style: module docstring with the command, functions with one-line docstrings, no markdown files in the repo outside `competition/`.

---

## S1 `worlds/data/blocklist.py` and `worlds/data/blocklist.json`
- **Purpose:** find held-out nouns and near names in any text.
- **Data file:** a list of 60 objects, one per key of `HELD_OUT_SIBLINGS`: `{"noun": str, "forms": [str], "near": [str], "ask": [str]}`. `ask` must be empty before use (the lead empties it).
- **API:** `find_held_out(text: str) -> list[str]` returns the held-out nouns hit. Matching: lower-case; hyphens and spaces are interchangeable and optional inside a term (`go-kart`, `go kart`, `gokart`); word boundaries on both ends; a trailing `s` or `es` allowed; the noun itself, every `form` and every `near` term count.
- **CLI:** `--report <master.jsonl>` prints hits by word and by field. `--scan-prompts <file.jsonl>` scans the `text` field and prints `N hits`, exit 1 if N > 0. `--scan-file <file.jsonl>` scans every string value in every line (used on training files).
- **Tests:** each of the 60 nouns is found in "a `<noun>`" and its plural; `go kart`, `beanbag`, `clocktower` are found; `karting` only if listed; "a crowned king" does not hit `crown` (word boundary) but "tree crown" does; a file with `ask` entries left raises.

## S2 `worlds/data/build_master.py`
- **Purpose:** build `master.jsonl` (fields in `steps/03-master-table.md`, section 2).
- **CLI:** `--runs <path to $ITEMS_DATA/> --out <master.jsonl>`.
- **Behaviour:** read every input listed in step 03, section 1. For candidate rows take `id`, `prompt`, `item`, `notes`, `thinking`, `teacher`, `critic`, `comparison_only`, `tokens`. Join judge scores by prompt id and candidate key the way `pick_and_pairs.py` does (later judge files win). For Mini rows join `review.jsonl` `scores` by run. Grade every item again with `grade_item(item, prompt)` and `resolve_failure` to fill `valid`, `fail_code`, `structure`, `warnings`. Fill `held_out_hit` with S1 over `prompt_text`, `item.name`, each `part`, `parts_line`, `maker_thinking`. Fill `example_copy`: voxelize the item and each of the 12 files in `worlds/items/examples/`, same grid only, overlap = shared cells / union of cells, keep the highest. Set `prompt_style` (`generator` when the prompt has a `noun` and a category outside terrain, `terrain` for categories `terrain` and `terrain_item`, `csv_long` for ids starting `csv-`, `csv_noun_short` for the noun prompts of step 04). Set `teacher_route` from the provider (`vibe`, `codex`, `mistral` to `api`, `meta` to `api`, `openrouter`, `nebius`, `modal-inkling` to `modal`). Leave `tok_*`, `split`, `use` null. Print counts per source file and per `set`.
- **Hard stops:** a trainable row without `teacher_model`; a `comparison_only` row that is not TRELLIS/gen3d; a line holding a judge-text key; duplicate `row_id`. Judge/score/structure fields stay null on unjudged rows — the master table organizes first, judging fills them later.
- **Tests:** a tiny fixture folder with one row of each kind gives the expected lines; a Claude-maker row comes out with `comparison_only: false` and its `teacher_model` kept; a fixture with a `problems` key in a candidate row is refused; `row_id` is unique.

## S3 `worlds/data/recheck_failed.py`
- **Purpose:** turn Mini's failed tries into graded rows.
- **CLI:** `--in <failed.jsonl>` (repeatable) `--out <mini-failed.jsonl>`.
- **Behaviour:** for each row and each of its `rounds`, take `reply`. Keep `fail_code` when present. Otherwise: skip empty replies (code `empty`); if the reply is exactly 2,000 characters long treat it as cut and skip (code `cut`); else grade it with `parse_item` and `check_item_voxels` and set the code from the first error. Write one line per usable try: `id`, `prompt`, `reply_text`, `fail_code`, `run`, `round`, `source_file`, `source_line`. Print counts by code.
- **Tests:** a reply with `15.5` as a box corner gets `bad_number`; an empty reply is skipped; a 2,000-character reply is skipped; a row with a saved `fail_code` keeps it.

## S4 `worlds/data/make_prompts.py`
- **Purpose:** write prompt files for makers. Two subcommands.
- **`generator --per-noun 8 --seed-base 1000 --out <dir>`:** for seeds from `seed-base` upward, call `build_item_prompt(seed, index, "train")` for index 0 to 299 and collect prompts per noun until each of the 240 train nouns has 1 bare prompt (no modifiers, no extra) and `per-noun - 1` others with different `text`. Never the `held_out` split, never a seed under 100. Give each prompt the id `gen-<seed>-train-<index>` and `bare: true/false`. Refuse any prompt S1 hits (there should be none).
- **`nouns --nouns <nouns.json> --per-noun 3 --seed-base 2000 --out <dir>`:** for each `{"name", "grid"}` build 1 bare prompt and `per-noun - 1` with modifiers, using the generator's own lists and phrase code (`COLOURS`, `MATERIALS`, `STYLES`, `SIZES`, `Noun`, `_pick_modifiers`, `_phrase`, `_article` imported from `worlds.gen.item_prompts`; do not edit that file). Build each as a `Noun` with category `objects`, shape `round`, `symmetric=True`, `airborne=False`: the category only decides which modifiers may be drawn, and the other three are not written to the prompt file. Rows hold `id` (`noun-<k>-<j>`), `text`, `grid`, `airborne: false`, `noun`, `prompt_style: "csv_noun_short"`, `bare`.
- **Both write:** `prompts.jsonl`; `prompts.c1.jsonl`, `prompts.c2.jsonl`, `prompts.c3.jsonl` (the same rows rotated by 0, 3 and 6 places, bare prompts first in `c3`); `bare.jsonl`.
- **Tests:** same arguments give the same files; no held-out noun; no duplicate text; every noun has exactly one bare prompt; the eval's prompts for seed 0 `held_out` are unchanged before and after importing this module.

## S5 `worlds/data/csv_nouns.py`
- **Purpose:** have Mistral name the head noun of each CSV prompt. **The model call is the point: an agent must not name them.**
- **CLI:** `--prompts <prompts.jsonl> --provider mistral --model mistral-large-4-0 --env-file .env --out <nouns-raw.jsonl>`, then `--finish <nouns-raw.jsonl> --out <nouns.json>`.
- **Behaviour (call):** batches of 50 prompts through `worlds.gen.teach.chat`, asking for a JSON list of `{"id", "noun"}` where `noun` is the 1 to 3 word name of the main thing. Save raw replies. Resume by id.
- **Behaviour (finish):** lower-case, strip articles; drop generator nouns (all 300), S1 hits, nouns in fewer than 2 prompts, and the vague list (`frame`, `unit`, `set`, `model`, `piece`, `stand`, `box`, `block`, `cluster`, `module`, `node`, `container`, `figure`, `fragment`, `study`, `complex`, `head`). Grid = the most common grid among the noun's prompts. Write `[{"name", "grid", "csv_prompts"}]` sorted by count.
- **Tests (no network):** the finish step on a fixture drops a held-out near name, a generator noun and a vague head, and picks the majority grid.

## S6 `worlds/data/select_rows.py`
- **Purpose:** apply the rules of `steps/05-select-clean-split.md`, section 1, in order.
- **CLI:** `--master ... --out selected.jsonl --report selection-report.json`; `--contamination --selected ... --eval-seeds 0-9 --n 300 --out contamination.json`.
- **Behaviour:** every rule sets `split` and `exclude_reason` on the rows it removes and never touches other fields. `split` is `train` or `excluded`: there is no validation set (decided Dec 7), every kept row trains. Seed 42 for the caps. The held-out rule is strict: any hit, any sense. The report counts rows by reason, style, maker, score, category and noun (all 240 train nouns, with the ones that have no kept row listed apart). The script exits non-zero when a kept row has a held-out hit, a missing `teacher_model`, or a Claude **critic** (Claude makers are allowed and named since Dec 8).
- **Contamination mode:** builds held-out prompts with `generate_item_prompts(seed, n, "held_out")` for each seed; counts exact text matches with train prompts, S1 hits in train prompts, and matches after removing the noun from both texts.
- **Tests:** each rule on a small fixture (one test per rule); order matters (a held-out row is excluded even if it has the best score); a part label `crown` on a tree is excluded; the per-prompt cap prefers a second maker; the maker cap never drops a prompt's only row.

## S7 `worlds/data/build_files.py`
- **Purpose:** write the Halo training files of `steps/06-training-files.md`.
- **CLI:** `sft --selected ... --style P|M [--replay replay.jsonl] [--only-prompts ids.txt] [--mini-max-tokens 5000] [--limit N] --out <dir>`; `pairs --selected ... --failed mini-failed.jsonl [--limit N] --out <dir>`; `groups --samples <samples.jsonl> --out <dir>` (step 10 only).
- **Behaviour:**
  - messages from `build_item_guide()` and `build_item_request(text, grid)`;
  - `lay_out(item) -> str`: head keys `version`, `grid`, `name` on the first line, then `"commands": [`, one command per line with `json.dumps(command)` after reordering its keys to `part`, the shape key, `block`, `hollow`, then `]}`. The same shape as the example text that `build_item_guide()` builds;
  - after `lay_out`, parse the text with `parse_item` and compare voxels with the original item's (`check_item_voxels`): any difference raises;
  - P style: `reasoning_content` = Parts line, `content` = laid-out item. M style: `reasoning_content` = `maker_thinking`, `content` = Parts line, newline, laid-out item;
  - every message carries `role`, `content`, `reasoning_content` (null where none), unless `--assistant-only-reasoning` is passed (the T3 decision);
  - flat extra columns only; no floats outside `rewards`;
  - pairs: rules of step 06, section 3. A failed reply is split at its first `{`. If the JSON does not parse, the try is skipped;
  - writes `<name>-train.jsonl` with every row, and `<name>-test.jsonl` as a seeded copy of 100 train rows (20 for pairs): a placeholder because Halo needs a `test` split, never used to decide anything; plus a `build-report.json` (counts, token sums, makers).
- **Hard stops:** S1 hit in any written string; a judge-text key; a Claude **critic** (Claude makers allowed, named, Dec 8).
- **Tests:** `lay_out` keeps voxels equal for the 12 example items and for an item with `.5` radii; a P row and an M row match the examples in step 06; a pair has the same spacing on both sides; a row with a held-out word in a part label is refused.

## S8 `worlds/data/replay_rows.py`
- **Purpose:** general replay rows from Mini's own answers.
- **CLI:** `--n 300 --seed 7 --env-file .env --out replay.jsonl` (needs `--with datasets`).
- **Behaviour:** stream `HuggingFaceH4/ultrachat_200k`, split `train_sft`; take the first user turn of rows chosen by a seeded shuffle, skipping turns over 1,500 characters and any S1 hit; call provider `modal-inkling` (`worlds.gen.teach.chat_reply`, which returns the text and the thinking) with only that user turn, no system text, `max_tokens` 8,000; drop empty answers and rows over 6,500 tokens (rough count: characters / 2.5); write rows in the replay shape of step 06. Resume by row index.
- **Tests (no network):** the row builder on a fake reply gives the right shape; an empty answer is dropped.

## S9 (dropped)
- A script that picked the checkpoint by validation loss. Not needed: there is no validation set, and checkpoints are chosen by the quick score on seed 0 (step 07, task 7.6).

## S10 `worlds/eval/compare_runs.py`
- **Purpose:** compare two eval folders, and build the final table.
- **CLI:** `--a <dir> --b <dir>`; `--report --base <dirs...> --tuned <dirs...> --out final-results.json`.
- **Behaviour:** read `items.jsonl` from each folder; join by prompt `id` (refuse if fewer than 90% of ids are shared); per run print valid rate, composite mean (the same `resolve_composite` as `run_item_eval.py`), tokens per item, share with `output_tokens` at or over the run's budget, failures by code; print `b minus a` on the composite with a paired bootstrap 95% interval (2,000 resamples of prompts, seed 0) and on valid rate; print `KEEP b` when the composite interval is above 0 and b's tokens are at most 1.2 x a's, else `KEEP a`. Report mode does the same per seed and pooled.
- **Tests:** identical runs give an interval around 0 and `KEEP a`; a run that fixes 30 of 100 failures gives an interval above 0.

## S11 `pipeline/modal_jobs/item_jobs.py`
- **Purpose:** every Modal job the plan needs besides the eval. Copy the image, env and volume block from `pipeline/modal_jobs/smoke_inkling.py` (image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `whitehalo==1.3.0` pin, env `PYTHONPATH=/workspace`, `CUDA_DEVICE_MAX_CONNECTIONS=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `HF_HOME=/mnt/halo/hf`, `HF_DATASETS_CACHE=/mnt/halo/hf/datasets`, `TMPDIR=/mnt/halo/tmp`, `HALO_DATA_ROOT=/mnt/halo`, `HALO_IN_CONTAINER=1`; volume `halo-runs` at `/mnt/halo`; secret `huggingface-secret`). App name `halo-item-jobs`.
- **Functions (each also a `modal run pipeline/modal_jobs/item_jobs.py::<name>` entry):**
  - `train(method, config, timeout_min)`: GPU `H200`, function timeout 6 hours, an inner stop at `timeout_min`. Runs in `/workspace`: `python scripts/training/sft.py <config> --report_to=none` for `sft`, `scripts/training/preference/smpo.py` for `smpo`, `scripts/training/preference/dpo.py` for `dpo`, `scripts/training/grpo/offline.py` for `grpo-offline`. Samples `nvidia-smi` every 5 seconds for the peak (as `pipeline/modal_jobs/eval_items.py` does), commits the volume every 10 minutes and at the end, prints the last 60 lines of `<output_dir>/log/run.log`, returns the exit code, raises if it is not 0.
  - `merge(adapter_dir, output_dir)`: GPU `H200`, `memory=131072`. Runs `python scripts/after_training/merge_peft_adapters.py --adapter_dir <a> --output_dir <o> --device_map auto`. Commits. Prints the file list.
  - `prep(train, test, out)`: CPU, 16 GB. `load_dataset("json", data_files={"train": train, "test": test}).save_to_disk(out)`; prints features and counts; commits.
  - `render(out)`: CPU. The three renders of step 02, T3, with `AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", revision=<pinned>)` and `apply_chat_template(..., tokenize=False)`; plus `prompt_tokens=<n>` for the system and user turns with `add_generation_prompt=True`.
  - `export_adapter(adapter_dir, output_dir)`: CPU, 32 GB. Runs `halo run export-engine-adapter --adapter_dir <a> --output_dir <o>` in `/workspace` (the command in `agent-docs/models/inkling2.md`, "Serving a saved adapter"; the output folder must not exist). Prints the tool's refusal in full if it refuses. Commits.
  - `tokens(path)`: CPU. Fills `tok_prompt`, `tok_thinking`, `tok_answer` in a `master.jsonl` on the volume. Needs `worlds/` mounted (`add_local_dir` as in `pipeline/modal_jobs/eval_items.py`) for `build_item_guide`, `build_item_request` and `lay_out`.
- **Checks:** `modal run pipeline/modal_jobs/item_jobs.py::render --out /mnt/halo/data/item-v1/t3-render.txt` works before anything else is trusted.

## S12 `worlds/data/sample_page.py`
- **Purpose:** the page the lead reads before the freeze.
- **CLI:** `--file <sft-train.jsonl> --n 100 --seed 7 --out <sample-100.html>`.
- **Behaviour:** one card per row: prompt, maker and route, score, Parts line, the item text, and a render (`render_sheet(build_lowpoly(item))` as `judge_candidates.py` does, PNG inlined). Plain local HTML, no network. Opened in a local browser (never a Claude artifact).

## S13 `worlds/eval/general_check.py` (only if step 09, task 9.4 runs)
- **Purpose:** a small base-against-tuned look at general ability.
- **Behaviour:** 100 GSM8K test questions and 100 IFEval prompts (public sets, downloaded at run time, no key), generated with `generate_transformers`, graded by exact final-number match (GSM8K) and by IFEval's own checkers if importable, else a stated subset. Writes `summary.json` per model. Needs a DECISIONS row (it adds an eval).

## S14 `worlds/eval/quick_eval.py`
- **Purpose:** a thin wrapper for the many seed 0 scores. It adds a guard and a log, and nothing else: generation and grading are the official script's (`run_item_eval.py --engine vllm`, E2), so a score made here is the same kind of number as the final table's.
- **CLI:** `--gen_seed N --n 300 --split held_out --provider modal-inkling --model <served name> --max_tokens <BUDGET> --temperature 0.7 --workers 48 --env-file .env --out <dir> [--url <base url>] [--reasoning_effort <level>] [--samples K]`.
- **Behaviour:**
  1. read `--env-file`; set `VLLM_SERVER_URL` from `--url` or `MODAL_INKLING_URL`, and `VLLM_API_KEY` from `MODAL_INKLING_KEY`;
  2. **seed guard:** refuse `--gen_seed` 1, 2 or 3 for any `--model` other than `thinkingmachines/Inkling-2-Mini`, unless `$ITEMS_DATA/training-data-plan/data/frozen.json` exists (step 05, section 3);
  3. call the official script's `main` with `--engine vllm --model <model> --n <n> --split <split> --gen_seed <N> --seed <N> --max_new_tokens <max_tokens> --temperature <t> --concurrency <workers> --visual none --out <out>`;
  4. **looks log:** after a seed 0 run append one line to `$ITEMS_DATA/training-data-plan/data/seed0-looks.md` (time, model name, valid rate, composite);
  5. `--samples K` (step 10 only): K replies per prompt with different seeds, written to `<out>/samples.jsonl` with their grade, through the same request code.
- It holds no request code of its own.
- **Tests (no network):** with the engine's request function faked, 3 prompts give a `summary.json` with `n` 3; a trained model name with `--gen_seed 2` is refused without `frozen.json`; a seed 0 run adds exactly one line to the looks log.

## S15 `pipeline/modal_jobs/serve_inkling_merged.py`
- **Purpose:** serve a merged checkpoint from the volume (T7 route 2, and stage scoring when route 1 is not available).
- **How:** a copy of `pipeline/modal_jobs/serve_inkling_mini.py` with: app name `halo-inkling-merged`; `MODEL` read from the env var `INKLING_MERGED_DIR` (a path under `/mnt/halo/checkpoints/`); no `--revision`; `--served-model-name` the same path and `item`; speculative decoding off (the draft head ships with the hub release, not with a merge); the same key secret; the same `INKLING_LORA` option as E3.
- **Check:** `INKLING_MERGED_DIR=/mnt/halo/checkpoints/t5-merged modal deploy pipeline/modal_jobs/serve_inkling_merged.py`, then `/health` answers 200 and one chat request returns text.

---

## Edits to existing files

### E3 `pipeline/modal_jobs/serve_inkling_mini.py` (Stage 0, T7)
- When the env var `INKLING_LORA` is set (space-separated `name=path` pairs), `serve_command()` adds `--enable-lora`, `--max-lora-rank` (from `INKLING_LORA_RANK`, default 16), `--lora-target-modules qkvr wo_ud`, and `--lora-modules` with each pair. Source of the flags: `agent-docs/models/inkling2.md`, "Serving a saved adapter", and [V: https://docs.vllm.ai/en/latest/features/lora.html]. Pass the values into the image env the way `INKLING_SPEC` is passed.
- Unset, the command is unchanged.
- Test: with it unset the built command equals today's; with one pair it holds the four new flags.

### E2 `worlds/eval/run_item_eval.py` and `worlds/eval/generate.py`: the engine switch (**required, build first; needs a DECISIONS row: it changes the eval**)
- **New argument `--engine {vllm,transformers}`, default `vllm`.** The organizers' rerun calls a vLLM server (`SUBMIT-CHECKLIST.md`, "Rerun environment").
- **`--engine vllm`:**
  - the server's base URL comes from `--server_url`, else the env var `VLLM_SERVER_URL`; with neither, exit with a clear message that names both and `--engine transformers`;
  - one `POST <url>/v1/chat/completions` per prompt, standard library only (`urllib`, as `worlds/gen/teach.py` does; share its retry logic for HTTP 5xx, 429 and dropped connections): `{"model": <--model>, "messages": build_item_messages(text, grid), "max_tokens": <--max_new_tokens>, "temperature": <--temperature>, "seed": <--seed> * 100000 + <prompt index>}`, plus `"reasoning_effort"` only when `--reasoning_effort` is given;
  - `Authorization: Bearer <VLLM_API_KEY>` only when that env var is set. The judges' server has no key;
  - `--concurrency` requests open at once (default 48), `--batch_size` is ignored by this engine;
  - the row's `output` = the reply's reasoning text (the `reasoning_content` or `reasoning` field of the message, whichever the server returns), a newline, then its `content`: what the transformers engine's decoded output holds. `output_tokens` = `usage.completion_tokens`;
  - a request that fails after its retries gives an empty output with 0 tokens and is counted in `summary["request_errors"]`;
  - `--model` is the name the server serves: `thinkingmachines/Inkling-2-Mini` for the base, `item` for our adapter. `--adapter` is refused with this engine (the server holds the adapter).
- **`--engine transformers`:** today's code path, unchanged (`--model`, `--adapter`, `--batch_size`).
- **Summary gains:** `engine`, `max_new_tokens`, `cap_hit_share` (share of rows with `output_tokens >= max_new_tokens`), `request_errors`, and `seconds` already there.
- **Docstring:** the eval command with every argument explained; the server launch command of `steps/01-eval-budget.md`, section 1, with the image `public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133` and one H100; how to fetch the released adapter to a folder; the transformers fallback line.
- **Grading is untouched** and stays pure Python. `--grade-dir` keeps working.
- **Tests** (extend `worlds/tests/test_item_eval.py`, no network: fake the request function): the request body holds the eval's exact messages, `max_tokens`, `temperature` and the per-prompt seed; no `Authorization` header without `VLLM_API_KEY`; reasoning and content are joined in `output`; `completion_tokens` lands in `output_tokens`; a failed request scores 0 and is counted; `--engine transformers` gives the same summary keys as before plus the new ones; `--adapter` with `--engine vllm` is refused.
- Rules from `AGENTS.md` for the reproduce command: it runs through an interpreter, needs no token, installs nothing, writes outside the repo tree.

### E1 `pipeline/modal_jobs/eval_items.py` (only for the transformers fallback)
- Pass `--engine transformers` to the script (the default is now `vllm`).
- `timeout=45 * 60` becomes `timeout=14 * 60 * 60`; write `run.json` (`returncode`, `seconds`, `peak_gpu_mib`, the command) into `out_dir` on the volume; commit the volume every 10 minutes.
- Used by: the 32-prompt merge check of step 08, and any fallback run.

## S16 `worlds/data/combine_adapters.py` (only if a Stage 3 adapter is kept)
- **Purpose:** one LoRA adapter over the hub release that equals the SFT adapter plus the Stage 3 adapter, so one server request can use it.
- **CLI:** `--first <SFT checkpoint dir> --second <Stage 3 checkpoint dir> --out <dir>` (runs in the Halo image through `pipeline/modal_jobs/item_jobs.py`, it needs `safetensors` and `torch`).
- **Behaviour:** both adapters must target the same modules with rank 16 and alpha 32. For each module write `lora_A = concat(A1, A2)` along the rank axis and `lora_B = concat(B1, B2)` along the rank axis, so `B A = B1 A1 + B2 A2`. Write `adapter_config.json` with `r: 32`, `lora_alpha: 64` (the same scaling of 2), the base model and revision of the first adapter. Refuse differing module sets, ranks or scalings.
- **Caveat:** the second adapter was trained on merged bf16 weights, so the sum equals the trained model up to bf16 rounding of the merge. Hence the seed 0 check in step 09, task 9.1b.
- **Tests:** on random small tensors, `B A` of the output equals `B1 A1 + B2 A2`; mismatched modules are refused.

## S17 `worlds/data/convert_external.py` (Stage 1, step 04 task 4.7; lead's decision Dec 8)

- **CLI:** `--datasets <path to scrape/02-datasets/datasets.jsonl> --downloads <path to 02-datasets/downloads> --out <ext folder with rows.jsonl + report.json> [--only hf-ccore-ThreeJS-3D-Scenes,...]`.
- **Behaviour:** read only datasets with `verdict: allowed`. For voxel-array datasets (ccore v1/v2/mirrors, saidutta69 Extended): load each `voxel` grid, map colours to the nearest `PALETTE` block, split into connected bodies (`find_bodies`), write one `item.v1` per body (greedy box/sphere/round commands per body bounding shape), then gate with `check_item_voxels` + `grade_item`; failed rows are dropped and counted. For three.js HTML datasets (Fable-Kawaii): render with `worlds/items/render.py` and voxelize at grid 16/24/32, or parse primitive calls directly; same gate. Prompts-only sources (BlendNet, scrape/03-real-prompts) are emitted as a scanned prompt list (`0` blocklist hits required), never as rows.
- **Row fields:** `set: ext`, `source` = dataset id, `license` from `datasets.jsonl`, `teacher_model` = the dataset's upstream generator as recorded there, `prompt_credit: "public dataset <id>"`, `prompt_text` from the dataset, `item` = converted item, `judge_score`/`structure`/etc. **null** (filled by the judging pass, not here), `comparison_only: false`.
- **Hard stops:** a dataset row with license not in MIT/Apache-2.0/CC-BY-4.0; any blocklist hit in an emitted prompt; a converted item whose re-voxelized cells differ from the source grid beyond a stated tolerance.
- **Tests:** a 4x4x4 fixture voxel grid converts to commands that voxelize back to the same cells; a NC-licensed fixture dataset is refused; a prompt containing a held-out noun is refused.
