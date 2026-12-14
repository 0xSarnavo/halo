# Step 08 (Stage 3): DPO and SMPO from the SFT adapter, against "just more SFT" (cap $30)

**Goal.** Try one preference stage on top of the best SFT model, and keep it only if it beats spending the same GPU time on more SFT.
**Halo pages:** `agent-docs/training-methods/preference/README.md`, `preference/dpo.md` (`#reference-model`, `#text-rows`), `preference/smpo.md`, `agent-docs/optimization/peft.md#merging-adapters`, fields in `agent-docs/reference/configuration-reference.md` (`#smpoconfig`, "DPOConfig", `#other-script-arguments`). Recipes to copy keys from: `examples/preference/gptoss/smpo-gptoss-20b-tulu3-prefmix-ep.yaml`, `examples/preference/muse_glimmer/dpo-muse-glimmer-30b-tulu3-prefmix.yaml`. Halo ships no preference recipe for Mini: step 02, T5 is the proof it runs.
**Needs:** the chosen SFT checkpoint (step 07, called `item-sft-full/checkpoint-<N>` below), `pairs-v1` (step 06), T5 passed, the lead's go at the Stage 2 gate.
**Scoring:** the official engine through `quick_eval.py`, seed 0, 300 prompts, as in step 07, task 7.3.
**If a preference adapter is kept**, the release needs one adapter over the hub release: step 09, task 9.1 says how (S16).

## 1. Why, and what to expect

- Pairs: a good teacher item against the untrained Mini's own failed try, formatted alike (step 06, section 3).
- Evidence for a preference stage after SFT: Tülu 3 trains SFT, then DPO, then RL, and adding answers from its own SFT model to the preference data beat outside data alone [V: https://arxiv.org/abs/2411.15124]. Pairs from the model's own samples, labelled by tests, lift code models that already had SFT [V: https://arxiv.org/abs/2406.06887].
- Evidence for care: DPO can lower the chosen answer's likelihood too, most when the two answers are close in edit distance [V: https://arxiv.org/abs/2402.13228] or look alike inside the model [V: https://arxiv.org/abs/2410.08847]. Our pairs are close (two JSON items for one prompt). An NLL term on the chosen answer beside the preference loss was "crucial" in one study [V: https://arxiv.org/abs/2404.19733]. So DPO runs with an SFT anchor, and SMPO with its anchor on the chosen answer only.
- Honest expectation: the failures in the pairs come from the untrained model. If SFT already fixed them, this stage has little to teach. Task 8.1 checks that first.

## 2. Tasks

### 8.1 Do the old mistakes still happen? (5 minutes, no cost)
`python3 -c "import json;s=json.load(open('$ITEMS_DATA/evals/quick-full-e<K>-g0/summary.json'))['all'];print(s['valid_rate'],s['failures'])"` (the chosen epoch's folder)`
- If the valid rate is 0.98 or more and `bad_number`, `out_of_grid`, `floating_part`, `bad_value` together are under 5 of 300: tell the lead the stage is unlikely to help. Run it only on their word.

### 8.2 Merge the best SFT adapter into the weights (about 15 minutes, about $1.50 [U])
```bash
cd "$REPO"
modal run pipeline/modal_jobs/item_jobs.py::merge --adapter-dir /mnt/halo/checkpoints/item-sft-full/checkpoint-<N> \
  --output-dir /mnt/halo/checkpoints/item-sft-full-merged
```
- Done check: `modal volume ls halo-runs checkpoints/item-sft-full-merged` lists `config.json` and `model-*.safetensors`.
- Sanity (about $1.50 [U], transformers, the trained model answers fast): 32 prompts with the merged weights, to set beside the adapter's quick score on the same 32 prompts: `modal run pipeline/modal_jobs/eval_items.py --n 32 --gen-seed 0 --seed 0 --batch-size 32 --max-new-tokens <BUDGET> --model /mnt/halo/checkpoints/item-sft-full-merged --name merge-check-merged`. Valid count within 4 of the adapter's on those 32. If not, stop and ask.

### 8.3 Configs (full YAML)

`TDP/data/configs/smpo-v1.yaml`:
```yaml
model_name_or_path: /mnt/halo/checkpoints/item-sft-full-merged
pad_token: "<|endoftext|>"
moe_balancing: none
use_peft: true
lora_dropout: 0.0
lora_target_modules: '.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear'

dataset: /mnt/halo/data/item-v1/pairs-v1      # folder with train and a placeholder test, columns prompt, chosen, rejected

beta: 1.0
target_margin: 0.4
initial_margin: 0.2
chosen_sft_ratio: 1.0
loss_type: smooth_lower_bound

per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 8
gradient_checkpointing_kwargs:
  use_reentrant: true
learning_rate: 1.0e-05
lr_scheduler_type: cosine
warmup_steps: 5
num_train_epochs: 2
seed: 42

max_length: 4096
max_prompt_length: 2048

generate_eval_examples: false
output_dir: /mnt/halo/checkpoints/item-smpo-v1
save_strategy: epoch
save_only_model: true
eval_strategy: "no"
logging_steps: 1
report_to: none
```
`TDP/data/configs/dpo-v1.yaml`: the same file with the SMPO block replaced by
```yaml
beta: 0.1
loss_type: [sigmoid, sft]
loss_weights: [1.0, 1.0]
```
and `max_prompt_length` removed (DPO has no such field), `output_dir: /mnt/halo/checkpoints/item-dpo-v1`.

`TDP/data/configs/sft-extra.yaml`: the `sft-full.yaml` of step 07 with `model_name_or_path: /mnt/halo/checkpoints/item-sft-full-merged`, no `model_revision`, `learning_rate: 2.0e-05`, `warmup_steps: 5`, `num_train_epochs` removed, `max_steps: <M>` (task 8.5), `save_strategy: steps` and `save_steps: <M>` (one save, at the end), `output_dir: /mnt/halo/checkpoints/item-sft-extra`.

Where each value comes from:
- `chosen_sft_ratio: 1.0`: SMPO's loss adds `chosen_sft_ratio x CE(chosen) + (1 - chosen_sft_ratio) x CE(rejected)` (`smpo.md`). The default is 0.8 and the recipes use 0.75 (`configuration-reference.md#smpoconfig`), which would train 20 to 25% on the failed answer. Our rejected answers are invalid, so 1.0.
- `beta: 1.0`, `target_margin: 0.4`, `initial_margin: 0.2`, `loss_type: smooth_lower_bound`: the shipped SMPO recipes [L]. Not tuned.
- DPO `beta: 0.1`: TRL's default [V: https://huggingface.co/docs/trl/dpo_trainer]. `loss_type: [sigmoid, sft]` with `loss_weights`: TRL's documented way to add the SFT loss to the preference loss [V: same page, "Multi-loss combinations"], and Halo's doc names it as the SFT anchor (`dpo.md`).
- `learning_rate: 1.0e-05`: TRL's tip for adapters, "≈1e-5" [V: same page]. Halo's recipes use 5e-6 (SMPO) and 5e-7 (DPO) for full fine-tuning [L]. Tülu 3 used 5e-7, beta 5, 1 epoch, length-normalised DPO, also full fine-tuning [V]. Ours is a LoRA, so the adapter tip applies. Still a starting value [U].
- `use_peft: true` on the merged base makes DPO's reference the merged SFT model with the new adapter off (`dpo.md#reference-model`). That is the right reference.
- `generate_eval_examples: false`: its default is `True` for DPO and SMPO (`configuration-reference.md#other-script-arguments`). Generation at eval would take hours at Mini's speed.
- `max_length: 4096`, `max_prompt_length: 2048`: SMPO splits the budget into a prompt share and an answer share (`#smpoconfig`). Step 06 keeps pairs whose prompt and answers each fit 2,000 tokens. DPO cuts prompt plus answer at `max_length` keeping the start, so the same filter protects it.
- `sft-extra` learning rate 2e-5: my choice for a continuation [U].

### 8.4 Train DPO and SMPO (at the same time, two GPUs; about 45 minutes each [U], about $4 each)
```bash
cd "$REPO"
modal volume put --force halo-runs $ITEMS_DATA/training-data-plan/data/configs configs
modal run --detach pipeline/modal_jobs/item_jobs.py::train --method smpo --config /mnt/halo/configs/smpo-v1.yaml --timeout-min 120
modal run --detach pipeline/modal_jobs/item_jobs.py::train --method dpo  --config /mnt/halo/configs/dpo-v1.yaml  --timeout-min 120
```
Inside the job: `python scripts/training/preference/smpo.py <config> --report_to=none` and `python scripts/training/preference/dpo.py <config> --report_to=none`, in `/workspace`.
- Watch (from `smpo.md` and `dpo.md`, "What to watch"): `rewards/accuracies` rises above 0.5; `logps/chosen` does not fall; for SMPO `sft_loss/chosen` does not climb. Both `logps/chosen` and `logps/rejected` falling together is the collapse the papers describe: stop that run.
- Done check: each output folder holds a `checkpoint-*` with `adapter_model.safetensors`, and `log/run.log` ends with a `train_runtime` line. Note the two runtimes.

### 8.5 The equal-compute SFT arm
- `M = round(max(train_runtime of DPO, train_runtime of SMPO) / seconds_per_step_of_full)`, where `seconds_per_step_of_full = train_runtime / global_step` from `item-sft-full/log/run.log`. Write `M` into `sft-extra.yaml`.
- `modal run --detach pipeline/modal_jobs/item_jobs.py::train --method sft --config /mnt/halo/configs/sft-extra.yaml --timeout-min 120`
- Done check: its `train_runtime` is within 15% of the longer preference run.

### 8.6 Score all three on seed 0 (official engine, about $1.50 each [U])
- Each of the three adapters sits on the merged SFT base. Serve by the route T7 proved:
  - Route 1: export each adapter with `item_jobs.py::export_adapter`, and serve the **merged base** with them (`INKLING_MERGED_DIR=/mnt/halo/checkpoints/item-sft-full-merged modal deploy pipeline/modal_jobs/serve_inkling_merged.py`, with `INKLING_LORA="smpo=... dpo=... extra=..."`). [U: route 1 was proven on the hub release; a merged base is route 2's test. If the merged base cannot be served, use the next line]
  - Route 2: merge each adapter into the merged base (`item_jobs.py::merge`, about $1.50 each), serve, score, remove.
  - No route (transformers fallback, on the lead's word): `modal run --detach pipeline/modal_jobs/eval_items.py --n 100 --split held_out --gen-seed 0 --seed 0 --batch-size 32 --max-new-tokens <BUDGET> --model /mnt/halo/checkpoints/item-sft-full-merged --adapter /mnt/halo/checkpoints/item-<run>/checkpoint-<N> --name tune-<run>-n100` (about $3 each [U]).
- Score: the `quick_eval` line of step 07, task 7.3, with `--out $ITEMS_DATA/evals/quick-smpo-g0`, `quick-dpo-g0`, `quick-extra-g0`.
- Compare: `python -m worlds.eval.compare_runs --a $ITEMS_DATA/evals/quick-full-e<K>-g0 --b $ITEMS_DATA/evals/quick-<run>-g0` for each, and DPO and SMPO each against `quick-extra-g0`.

### 8.7 The rule
- "Best SFT" = whichever of the chosen full-run checkpoint and `quick-extra-g0` has the higher composite.
- A preference run is **kept** only if all hold:
  1. its composite minus best SFT's, paired by prompt, has a 95% interval above 0;
  2. its tokens per item are not more than 20% above best SFT's;
  3. the lead looks at 20 of its items (10 random, 10 lowest composite) and sees nothing odd.
- If both pass: keep the higher composite. A tie goes to SMPO (no reference model, one less moving part).
- If neither passes and `sft-extra` beats the full run by rule 1: `sft-extra` becomes the SFT model.
- If nothing passes: the full-run checkpoint ships. Either way the three numbers go in the writeup, the failed ones too.
- Done check: `TDP/data/preference-results.md` holds the table and one line naming what ships. Add the DECISIONS row.

## 3. If it fails

| Problem | Fix |
|---|---|
| `loss_weights` or a list `loss_type` is refused by the image's TRL | Use `loss_type: sigmoid` alone, and say so in the results |
| Out of memory | `max_length: 3072`, rebuild pairs with answers under 1,500 tokens |
| "Filtered out N/M examples" with a large N | Replies were read as empty. Check `content` is filled on both sides |
| DPO loads a second 53 GB model | `use_peft: true` is missing |
| Loss is NaN (SMPO) | Keep `min_log_prob` and `lower_clip_percentile` at their defaults (`smpo.md`), lower the learning rate to 5e-6 |
| Merge refuses or the merged model scores differently | Stop and ask. Without a merge, only "continue the same adapter" is left, and Halo documents that for SMPO from Python only (`peft.md`), so skip the stage |

## 4. Stop and ask

- Before 8.4 if task 8.1 says the stage is unlikely to help.
- Before anything from this step ships: the lead confirms the rule's outcome.

| Item | Owner | Time | Cost [U] |
|---|---|---|---|
| 8.1 to 8.3: checks, merge, sanity | Agent | 40 min | $3 |
| 8.4, 8.5: DPO, SMPO, extra SFT (about 45 min each with the model load) | Agent | 1.5 h wall | $11 |
| 8.6: three quick scores, exports or merges, server starts | Agent | 1.5 h wall | $5 to $9 |
| 8.7 | Agent, **lead looks at 20 items** | 20 min | 0 |
| **Stage 3 total** | | | **about $19 to $23 (cap $30)** |
| If no serving route works | | | add about $5 |

**Gate:** after task 8.7, report spend and the three numbers. Wait for the lead's go before Stage 4.
