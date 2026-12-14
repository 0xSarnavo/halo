# Step 07 (Stage 2): SFT, pushed as far as it goes (cap $45)

**Goal.** The best LoRA adapter plain SFT can give by Dec 9 morning: two thinking arms for 2 epochs each, then the winner's style on the full set for 2 epochs plus 1 more, with a quick score on seed 0 at every epoch checkpoint. Every choice here is made on seed 0 (step 05, section 3 says what that costs and the rules that limit it).
**Halo pages:** `agent-docs/training-methods/sft.md`, `agent-docs/models/inkling2.md#inkling-2-mini`, recipe `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`, fields in `agent-docs/reference/configuration-reference.md` (`#sftscriptarguments`, `#commonscriptarguments`, "SFTConfig").
**Scripts:** S10 `compare_runs.py`, S11 `item_jobs.py`, S14 `quick_eval.py` (a thin wrapper around the official script's vLLM engine: the same eval as the final table, plus the seed guard and the looks log).
**Needs:** Stage 0 passed (step 01 and 02), steps 05 and 06, the eval budget `<BUDGET>`, the lead's go at the Stage 1 gate.

## 1. The runs

| Run | Rows | Epochs | What it answers | When |
|---|---|---|---|---|
| Arm P | about 700: the teacher's kept item, thinking = the maker's Parts line | 2 | Thinking style | Dec 8 midday |
| Arm M | about 700, the same prompts: Mini's own one-shot of 5,000 output tokens or less, thinking = Mini's own | 2 | Thinking style | Dec 8 midday |
| Full | the full set after the data freeze (about 4,500 to 5,200 [U]), winner's style, with replay rows | 2, then the 3rd | The entry. "Winner plus 1 epoch" is the epoch-3 checkpoint of this run | Dec 8 night |

Why the arms are small and matched, and the full run comes after: the two arms must see the same prompts to be a fair test, and Mini-thinking rows only exist for about 720 prompts [M]. The full set is not ready before the data freeze. This way the style is known by 16:00 and the first adapter that could ship exists then.

How the two arm sets are made (step 06, `build_files.py`):
- Take the prompts where Mini has a valid one-shot of at most 5,000 output tokens, with no held-out hit and no example copy, and where a kept teacher item also exists. 990 Mini rows on 724 prompts qualify before those filters [M]. Take 700 prompts with seed 7. One Mini row per prompt: the higher Sol score where Sol reviewed it, else the higher `structure`.
- Arm P: the teacher's item for those prompts, P style. Arm M: Mini's row, M style. All 700 rows train. Each set's `test` file is the 100-row placeholder copy of step 06.
- **A third "no thinking" arm is not worth a run now.** P is one line (about 40 tokens) away from none. The model card says setting effort to its minimum does not fully turn reasoning off [V: https://huggingface.co/thinkingmachines/Inkling-2-Mini], so an empty target fights the model. And rows without reasoning are what makes reasoning models lose valid reasoning [V: https://arxiv.org/abs/2605.21127]. If money is left in the reserve it is the first extra to try ($4 [U]).
- **Read P against M with care.** The arms differ in thinking style and in who made the item. Mini's short tries are also its simple ones: 12 commands at the median for tries of 4,000 tokens or less, 21 over all [M]. Small models do not reliably gain from long reasoning, and mixing short with long can help [V: https://arxiv.org/abs/2502.12143]. Planning before code helps [V: https://arxiv.org/abs/2303.06689].

## 2. The config (full YAML)

Save as `TDP/data/configs/sft-armP.yaml`. The other two differ only in the lines marked `# CHANGE`.
```yaml
# --- Model (Halo's Mini recipe, unchanged) ---
model_name_or_path: thinkingmachines/Inkling-2-Mini
model_revision: fcd43a4241eb71e9f56f5f4d4bb125438cc613d9   # the snapshot on the volume (pipeline/modal_jobs/serve_inkling_mini.py)
pad_token: "<|endoftext|>"
moe_balancing: none

# --- LoRA: r16, alpha 32 are the recipe's defaults, on the text tower's attention ---
use_peft: true
lora_dropout: 0.0
lora_target_modules: '.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear'

# --- Dataset ---
dataset: /mnt/halo/data/item-v1/sft-armP          # CHANGE: sft-armM, sft-full
conversation_field: prompt
assistant_message_template: "<|message_model|>"
train_on_completions_only: true
dataset_num_proc: 8
log_decoded_samples: true

# --- Sequence ---
packing: true
max_length: 8192
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 2                    # CHANGE: 4 for sft-full
gradient_checkpointing_kwargs:
  use_reentrant: true

# --- Optimizer ---
learning_rate: 1.0e-04
lr_scheduler_type: cosine
warmup_steps: 10                                  # CHANGE: 30 for sft-full
num_train_epochs: 2.0                             # CHANGE: 3.0 for sft-full
seed: 42

# --- Saving (no eval inside training: the test split is a placeholder copy, step 06) ---
output_dir: /mnt/halo/checkpoints/item-sft-armP   # CHANGE: item-sft-armM, item-sft-full
save_strategy: epoch
save_total_limit: 4
save_only_model: true
eval_strategy: "no"
logging_steps: 1
report_to: none
```
Where each value comes from:
- Everything under Model, LoRA, Sequence, `learning_rate`, `lr_scheduler_type`: Halo's tested Mini recipe [L]. Not tuned by us.
- `gradient_accumulation_steps`: the recipe uses 16, sized for 200k chat rows. Our set is small: a packed row of 8,192 tokens holds about 4 item rows, so at 16 one epoch of 5,000 rows is only about 80 optimizer steps. At 4 it is about 320. My choice [U].
- Epochs: Tülu 3 trained SFT for 2 epochs [V: https://arxiv.org/abs/2411.15124, Table 11]. Whether a 3rd helps is what the epoch-3 checkpoint answers.
- Row order: shuffled, no curriculum. One study found a small gain from ordering easy to hard [V: https://arxiv.org/abs/2405.07490]. Not worth a run here.
- `log_decoded_samples: true` writes `<output_dir>/log/train_sample.txt` (`configuration-reference.md#commonscriptarguments`), the proof that thinking and item render as intended.
- The full run's cosine schedule ends at epoch 3, so its epoch-2 checkpoint is not the same as a run that stopped at 2. It is still a fair "2 against 3 epochs" look. [U]
- The eval passes no reasoning level, so the template uses its default (0.9). Training rows carry none either, so they render the same way (step 01, point 6).

## 3. Tasks

### 7.1 Put configs and data on the volume
```bash
cd "$REPO"
modal volume put --force halo-runs $ITEMS_DATA/training-data-plan/data/configs configs
```
Datasets: step 06, task 6.4, once per dataset (`sft-armP`, `sft-armM`, later `sft-full`).

### 7.2 Train the two arms (at the same time, two GPUs)
```bash
cd "$REPO"
modal run --detach pipeline/modal_jobs/item_jobs.py::train --method sft --config /mnt/halo/configs/sft-armP.yaml --timeout-min 90
modal run --detach pipeline/modal_jobs/item_jobs.py::train --method sft --config /mnt/halo/configs/sft-armM.yaml --timeout-min 150
```
Inside the job, in `/workspace` of the image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, one H200:
`CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py /mnt/halo/configs/sft-armP.yaml --report_to=none` (the launch line in the recipe's header).
- Time and cost [U]: P about 30 minutes, $2.50. M about 60 minutes, $5 (its rows are longer). Training ran at about 2,000 tokens a second in the smoke test (`$ITEMS_DATA/smoke-inkling-2026-12-04.log`): P is about 700 rows x 2k tokens x 2 epochs = 2.8M tokens, M about 6.3M.
- Done check: `modal volume ls halo-runs checkpoints/item-sft-armP` lists two `checkpoint-*` folders and `log/run.log`; the last loss in `run.log` is well under the first; `log/train_sample.txt` shows `<|message_model|><|content_thinking|>`.

### 7.3 Score every epoch checkpoint on seed 0 (official engine, 300 prompts, about $1 each [U])
Serve the checkpoints by the route T7 proved (the server and flags of step 01, section 1), then for each:
```bash
cd "$REPO"
uv run -q --no-project --python 3.12 --with numpy python -m worlds.eval.quick_eval --gen_seed 0 --n 300 \
  --split held_out --provider modal-inkling --model <served name> --max_tokens <BUDGET> --temperature 0.7 \
  --workers 48 --env-file .env --out $ITEMS_DATA/evals/quick-armP-e2-g0
```
- Route 1 (adapters): export each checkpoint with `item_jobs.py::export_adapter`, start the server with all of them in `INKLING_LORA` (`armP-e1=/mnt/halo/adapters/armP-e1 armP-e2=... armM-e1=... armM-e2=...`), and pass `--model armP-e2`.
- Route 2 (merged): merge the checkpoint (`item_jobs.py::merge`, about $1.50 each), serve it, score it, stop the server, remove the merged folder. With this route score only each arm's epoch-2 checkpoint.
- No route (transformers fallback, only on the lead's word after T7 failed): `modal run --detach pipeline/modal_jobs/eval_items.py --n 100 --split held_out --gen-seed 0 --seed 0 --batch-size 32 --max-new-tokens <BUDGET> --adapter /mnt/halo/checkpoints/item-sft-armP/checkpoint-<N> --name tune-armP-e2-n100` (transformers, about $3 for P, about $6 for M [U]), and compare with a base run made the same way on the same 100 prompts only if the lead approves its cost (about $13 [U]).
- Done check: each folder has `summary.json` with `n` 300 (or 100).
- Always stop the server after a batch of scores: `modal app stop halo-inkling-mini`.

### 7.4 Compare, and pick the thinking style (gate G2)
```bash
cd "$REPO"
uv run -q --no-project --python 3.12 python -m worlds.eval.compare_runs \
  --a $ITEMS_DATA/evals/quick-armP-e2-g0 --b $ITEMS_DATA/evals/quick-armM-e2-g0
uv run -q --no-project --python 3.12 python -m worlds.eval.compare_runs \
  --a $ITEMS_DATA/evals/quick-base-g0 --b $ITEMS_DATA/evals/quick-armP-e2-g0
```
It prints, for the prompts both runs share: valid rate, composite, tokens per item, share at the cap, and `b minus a` on the composite with a paired 95% bootstrap interval (2,000 resamples, seed 0).
- Use each arm's better epoch (higher composite).
- **M wins only if the interval of `M minus P` is above 0.** Otherwise P (shorter, cheaper, and every teacher row already has it).
  - P wins: every row is P style. Mini's own items scored 4 or more by Sol may join in P style, at most 10% of train rows.
  - M wins: teacher rows stay P style (new nouns only exist there). Mini's own short rows join in M style, at most 20% of train rows.
- The winning arm's adapter is the first model that could ship.
- Write `TDP/data/sft-results.md`. Report spend. The full run needs the lead's go (it follows the data freeze).

### 7.5 The full run (Dec 8, 21:00, after the data freeze)
- Build `sft-full` in the winner's style (steps 05 and 06), config `sft-full.yaml`.
- `modal run --detach pipeline/modal_jobs/item_jobs.py::train --method sft --config /mnt/halo/configs/sft-full.yaml --timeout-min 300`
- Time and cost [U]: about 5,000 rows x 2k tokens = 10M tokens an epoch, 3 epochs = 30M tokens, about 4.2 hours, about $21.
- Done check: three `checkpoint-*` folders, and the train loss in `log/run.log` still falling or flat at the end.

### 7.6 Choose the checkpoint, on seed 0 only (Stage 2 gate)
- Quick score: task 7.3 for epochs 2 and 3 (and epoch 1 with route 1), names `quick-full-e2-g0`, `quick-full-e3-g0`.
- **Choice:** epoch 2 is the default. Epoch 3 replaces it only if `e3 minus e2` on the composite has its interval above 0.
- There is no validation set, so the only overfitting signal is this: if epoch 3 scores lower than epoch 2 on seed 0 while its train loss kept falling, note overfitting and keep epoch 2.
- The chosen checkpoint must beat `quick-base-g0` and the winning arm by the same rule. If it does not beat the arm, the arm ships and the lead is told.
- Add one line per scored model to `TDP/data/seed0-looks.md` (step 05, section 3, rule 3).
- Done check: `TDP/data/sft-results.md` holds one table (run, rows, epoch, valid rate, composite with interval, tokens per item, against base) and one line naming the SFT model.

## 4. If money is left in the reserve (in this order)

1. A "today's data only" run in the winner's style (the "before new prompts" point for the writeup), about $10 [U].
2. The "no thinking" arm on the 700-prompt set, about $4 [U].
3. LoRA rank 32 (`lora_r: 32`, `lora_alpha: 64`) on the full set, about $21. [U: the two keys are shown in `human-docs/modal.md`; the gain is a guess]

## 5. If it fails

| Problem | Fix |
|---|---|
| Out of memory | A row is too long. Check the 6,500 cap held. Lowering `max_length` is not the fix (rows over it are dropped) |
| Loss flat from the first step | Print `log/train_sample.txt`. The usual cause is a wrong `assistant_message_template` or empty assistant turns |
| "missing the ['test'] split" | The dataset folder has no `test` split (step 06, task 6.4) |
| The trained model still thinks for thousands of tokens | Check the rendered sample: is `reasoning_content` really in the row? Arm M teaches longer thinking by design |
| Valid rate under the base's | Stop. Read 20 failed outputs by `failure` code in `items.jsonl` before training anything else |
| A job shows no new log line for 10 minutes | Stop it and look (`competition/SETUP.md`) |

## 6. Stage 2 spend and gate

| Item | Cost [U] |
|---|---|
| Arms: train P and M | $7.50 |
| Arms: 4 quick scores, server starts | $5 |
| Full run, 3 epochs | $21 |
| Full run: 3 quick scores, exports | $4 |
| **Stage 2 total** | **about $38 (cap $45)** |
| If no serving route works (T7): scores through the transformers fallback | add about $15, and the lead decides first |

**Gate:** after task 7.6, report spend and the SFT table. Wait for the lead's go before Stage 3.
