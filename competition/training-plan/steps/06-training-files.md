# Step 06 (Stage 1): the training files

**Goal.** Turn `selected.jsonl` into the exact files Halo reads, one layout for every row, and put them on the Modal volume.
**Script:** S7 `build_files.py`, S8 `replay_rows.py`, S11 `item_jobs.py::prep`.
**Halo pages:** `agent-docs/data/dataset-formats.md` ("Required columns by method", "SFT", "Preference (DPO/SMPO)", "Offline GRPO", "Splits and combining").

## 1. What every row shares

- **Messages are the eval's own.** System text = `build_item_guide()`, user text = `build_item_request(prompt_text, grid)` (`worlds/items/guide.py`), exactly as `build_item_messages` does in `worlds/eval/run_item_eval.py`. The builder imports these functions. It never copies their text.
- **Thinking goes in `reasoning_content`** on the assistant message (step 02, T3). Whether the other messages carry `"reasoning_content": null` is the T3 decision. The examples below show the null form.
- **One layout for the item.** The builder writes the maker's item again in the layout of the guide's own example: the head on one line, then one command per line, `json.dumps` default spacing, keys in the order `part`, the shape, `block`, `hollow`. Values are never changed. After writing, it parses the text back and checks the voxels equal the maker's (`check_item_voxels`). A mismatch stops the build. This is formatting by code, not a model touching the row, and the dataset card says so.
- **The Parts line** is the maker's own `notes`. If it lacks the `Parts: ` prefix the builder adds those seven characters and nothing else.
- **Extra columns are flat**: text and whole numbers only (`row_id`, `teacher_model`, `teacher_route`, `prompt_style`, `noun`, `judge_score`). Halo reads decimals inside nested columns back rounded (`dataset-formats.md`, "Dataset maps"), so no decimals outside `rewards`.
- **No Opus words, no Sol words** anywhere. The builder only ever reads `judge_score`.

## 2. The files and one example row each

### 2a. SFT: `sft-train.jsonl`, `sft-test.jsonl` (the same shape for the sets `sft-armP`, `sft-armM`, `sft-full`)
**All selected rows go into `sft-train.jsonl`** (decided Dec 7: no validation nouns). Halo still needs a `test` split to load a folder, so `sft-test.jsonl` is a copy of 100 rows from the train file (seed 42). It is a placeholder, not held-out data. The configs set `eval_strategy: "no"`, so nothing is decided on it.
Halo needs a `prompt` column holding the whole conversation (`conversation_field: prompt`). Example (a real Mistral probe row, the item shortened with `...`):
```json
{"row_id": "probe:item-7-train-0:mistral", "teacher_model": "mistral-large-4-0", "teacher_route": "api", "prompt_style": "generator", "noun": "scooter", "judge_score": 4, "prompt": [{"role": "system", "content": "<text of build_item_guide()>", "reasoning_content": null}, {"role": "user", "content": "Prompt: a scooter\nUse grid 16. Write the item as one JSON object.", "reasoning_content": null}, {"role": "assistant", "reasoning_content": "Parts: rear wheel, rear hub, front wheel, front hub, deck, grip tape, stem, handlebar, grip left, grip right", "content": "{\"version\": \"item.v1\", \"grid\": 16, \"name\": \"scooter\", \"commands\": [\n{\"part\": \"rear wheel\", \"cylinder\": {\"axis\": \"z\", \"center\": [3, 2], \"radius\": 2, \"from\": 6, \"to\": 9}, \"block\": \"black\"},\n{\"part\": \"rear hub\", \"cylinder\": {\"axis\": \"z\", \"center\": [3, 2], \"radius\": 0.5, \"from\": 6, \"to\": 9}, \"block\": \"silver\"},\n...\n]}"}]}
```
(`judge_score` here is an illustration: the probe set is scored in step 02, T6.)
- Arm P style (default): `reasoning_content` = the Parts line, `content` = the item.
- Arm M style (Mini's own rows): `reasoning_content` = Mini's own saved thinking, `content` = Mini's Parts line, a newline, then the item.
- Replay rows: `prompt` = `[{"role": "user", "content": <UltraChat first user turn>, "reasoning_content": null}, {"role": "assistant", "reasoning_content": <Mini's own thinking>, "content": <Mini's own answer>}]`, `prompt_style: "replay"`, `teacher_model: "thinkingmachines/Inkling-2-Mini"`.

### 2b. Pairs for DPO and SMPO: `pairs-train.jsonl`, `pairs-test.jsonl`
Three columns, all message lists (`dataset-formats.md`, "Preference (DPO/SMPO)"). `prompt` is the conversation up to the answer. `chosen` and `rejected` hold one assistant message each.
```json
{"row_id": "pair:csv-656:m2:fail-3", "chosen_model": "mistral-large-4-0", "rejected_model": "thinkingmachines/Inkling-2-Mini", "fail_code": "bad_number", "prompt": [{"role": "system", "content": "<text of build_item_guide()>", "reasoning_content": null}, {"role": "user", "content": "Prompt: porcelain tea set with floral patterns\nUse grid 24. Write the item as one JSON object.", "reasoning_content": null}], "chosen": [{"role": "assistant", "reasoning_content": "<the teacher's own Parts line>", "content": "<the teacher's item, in the one layout>"}], "rejected": [{"role": "assistant", "reasoning_content": "<Mini's own Parts line from the failed reply>", "content": "<Mini's failed item, in the one layout>"}]}
```
- Halo drops a pair whose reply is empty or holds only reasoning (`dataset-formats.md`). So `empty` and cut-off (`parse`) failures are left out.

### 2c. KTO: not used
- Shape, for the record: `{"prompt": [...], "completion": [{"role": "assistant", "content": "..."}], "label": true}` (`agent-docs/training-methods/preference/kto.md`).
- Why not: TRL templates these rows itself, outside Halo's render checks, it needs a batch of 2 or more, and it refuses `reasoning_effort_field`. It adds risk and nothing the pairs do not give.

### 2d. Offline GRPO groups (only if step 10 runs): `groups-train.jsonl`
One row per prompt (`agent-docs/training-methods/grpo/offline.md#dataset`):
```json
{"row_id": "grpo:gen-3000-train-12", "prompt": [{"role": "system", "content": "<text of build_item_guide()>", "reasoning_content": null}, {"role": "user", "content": "Prompt: a red tractor\nUse grid 24. Write the item as one JSON object.", "reasoning_content": null}], "completions": [[{"role": "assistant", "reasoning_content": "<sample 1 thinking>", "content": "<sample 1 answer>"}], [{"role": "assistant", "reasoning_content": "<sample 2 thinking>", "content": "<sample 2 answer>"}]], "rewards": [0.85, 0.0]}
```

## 3. How pairs are built (negatives)

- **Rejected:** a failed Mini one-shot from `TDP/data/mini-failed.jsonl` (step 03, task 3.1). Keep codes `bad_number`, `out_of_grid`, `floating_part`, `bad_value`, `unknown_block`, `bad_type`, `unknown_field`, `wrong_grid`, and name-length errors. Drop `empty`, `parse`, and any reply that does not read as JSON. At most 2 per prompt, different codes first.
- **Chosen:** a kept teacher item (`use: sft`, score 4 or more) for the same prompt. If the prompt has none, no pair.
- **Formatted alike:** both sides in the winning arm's style. The failed reply is split at its first `{`: the text before is its Parts line, the JSON after is laid out again in the one layout (it parses, it just breaks a rule). So the two sides differ in the mistake, not in spacing or style. If arm M wins, pairs still use P style on both sides, because failed tries have no thinking saved [M].
- **Length:** `tok_prompt` at most 2,000, each answer at most 2,000 tokens (SMPO splits `max_length: 4096` into a prompt share and an answer share, step 08).
- **Held-out and example-copy rules** apply to both sides.
- **Test file:** Halo needs a `test` split. `pairs-test.jsonl` is a copy of 20 pairs from `pairs-train.jsonl` (seed 42). It is a placeholder, not held-out data, and the configs do not evaluate on it.
- Expected: 450 to 600 pairs [U].
- Not used: the 982 failed rebuild tries (they answered a fix request, and 550 come from 10 prompts) [M]. `$ITEMS_DATA/csv-rebuild/pairs.jsonl` (its labels are Opus scores).
- Why the model's own mistakes: negatives from the model being trained work better than someone else's [V: https://arxiv.org/abs/2404.14367; https://arxiv.org/abs/2406.06887]. These failures come from the untrained Mini, so some may be gone after SFT. Step 08 checks that before spending.

## 4. General replay rows (task 6.2)

- **What:** 300 first user turns from `HuggingFaceH4/ultrachat_200k` (split `train_sft`, MIT, the dataset Halo's Mini recipe uses), answered by the untrained Mini with its own thinking, through the server we already run (`pipeline/modal_jobs/serve_inkling_mini.py`, provider `modal-inkling`).
- **Why:** training rows with almost no thinking can make a reasoning model stop producing valid reasoning even where it should [V: https://arxiv.org/abs/2605.21127]. Mixing in general data made from the base model's own outputs keeps general ability better than third-party data [V: https://arxiv.org/abs/2506.09428], and replaying generic data can even help the target task [V: https://arxiv.org/abs/2603.04964]. LoRA already forgets less than full fine-tuning [V: https://arxiv.org/abs/2405.09673].
- **Share:** about 6% of train rows (300 of about 5,000). **The number is unverified**: I found no source that fixes a replay share for SFT. One paper's abstract only says a best setting exists (https://arxiv.org/abs/2510.11842). 6% is my choice. Step 09 checks its effect.
- **No benchmark questions** (no GSM8K, no IFEval), so nothing overlaps a general check.
- Command: `cd "$REPO" && uv run -q --no-project --python 3.12 --with numpy --with datasets python -m worlds.data.replay_rows --n 300 --seed 7 --env-file .env --out $ITEMS_DATA/training-data-plan/data/replay.jsonl`
- Before it: the server must be up: `cd "$REPO" && modal deploy pipeline/modal_jobs/serve_inkling_mini.py`. After it: `modal app stop halo-inkling-mini`.
- Done check: `wc -l` prints 250 or more (rows over 6,500 tokens or with an empty answer are dropped), each row has non-empty `reasoning_content` and `content`, the blocklist scan prints `0 hits`.
- Cost: about $2 [U]. If the server is down or slow: skip replay for the two arms, add it for the full run.

## 5. Tasks

### 6.1 Build the SFT files
```bash
cd "$REPO"
uv run -q --no-project --python 3.12 --with numpy python -m worlds.data.build_files sft \
  --selected $ITEMS_DATA/training-data-plan/data/selected.jsonl --style P \
  --replay $ITEMS_DATA/training-data-plan/data/replay.jsonl \
  --out $ITEMS_DATA/training-data-plan/data/files/sft-full
```
- Variants: `--name` and filters make the two arm sets (step 07): `--only-prompts <ids file> --style P` and `--style M --mini-max-tokens 5000`.
- Done checks: `sft-train.jsonl` and `sft-test.jsonl` exist; the script prints row counts by style and maker; `grep -c "looks_like\|\"problems\"" sft-train.jsonl` prints `0`; the blocklist scan over both files prints `0 hits`; every line parses and its last message is an assistant message with non-empty `content`.

### 6.2 Replay rows: section 4.

### 6.3 Build the pairs
`... python -m worlds.data.build_files pairs --selected $ITEMS_DATA/training-data-plan/data/selected.jsonl --failed $ITEMS_DATA/training-data-plan/data/mini-failed.jsonl --out $ITEMS_DATA/training-data-plan/data/files/pairs-v1`
Done check: `pairs-train.jsonl` has 400 or more lines, `pairs-test.jsonl` 20 (copies), and for 20 random pairs the script prints the two answers side by side with the failing code.

### 6.4 Put a dataset folder on the volume
Halo reads a local folder with `load_from_disk`, and needs a `train` and a `test` split (`halo/data/sources/loading.py`, `halo/data/sources/paths.py`: `TRAIN_TEST_SPLITS = ("train", "test")`). Build the folder inside the Halo image, so the `datasets` version matches:
```bash
cd "$REPO"
modal volume put --force halo-runs $ITEMS_DATA/training-data-plan/data/files/sft-full data/item-v1/files/sft-full
modal run pipeline/modal_jobs/item_jobs.py::prep --train /mnt/halo/data/item-v1/files/sft-full/sft-train.jsonl \
  --test /mnt/halo/data/item-v1/files/sft-full/sft-test.jsonl --out /mnt/halo/data/item-v1/sft-full
```
- The job runs `load_dataset("json", data_files={"train": ..., "test": ...}).save_to_disk(out)` and prints the features and row counts.
- Done check: `modal volume ls halo-runs data/item-v1/sft-full` lists `dataset_dict.json`, `train`, `test`.
- If the job fails with a type error on `prompt`: messages differ in keys. Apply the T3 decision (all three keys on every message).

## 6. Stop and ask

- The voxel check after re-layout fails for any row.
- Any file about to go to the volume shows a blocklist hit or a judge word.

| Task | Owner | Time | Cost |
|---|---|---|---|
| 6.1, 6.3 | Agent | 10 min to run (3 h to write and test S7) | 0 |
| 6.2 | Agent | 30 min | about $2 |
| 6.4 | Agent | 10 min per dataset | cents |

## 7. Stage 1 spend and gate

| Item | Cost [U] |
|---|---|
| Mistral API fallback for what Vibe could not do | $1 to $3 |
| CSV nouns named by Mistral | under $1 |
| Replay rows through the endpoint | about $2 |
| Token counts, dataset folders (CPU jobs) | under $1 |
| **Stage 1 total** | **about $5 (cap $5)** |
| Third maker | Meta partner credit, about $30, on the lead's word |
| Judging | Claude subscription calls |

**Gate (Dec 8, 20:00, the data freeze):** report the selection report, the contamination table, the 100-row page and the spend. Wait for the lead's sign-off before the full SFT run.
