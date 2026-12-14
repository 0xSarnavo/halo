# Step 10: offline GRPO, only if there is spare time

**Not on the schedule.** Start it only if the model freeze of step 09 is safe and at least 8 hours remain before it. The plan does not depend on it.

## 1. The one thing that decides it: can we sample from our trained model fast?

- Offline GRPO needs several scored answers per prompt from the model being trained. Answers from other models push on text the student would not write. Training only on a model's own good samples is close to GRPO in one study, and GRPO's edge there came from dropping prompts where every answer failed [V: https://arxiv.org/abs/2504.11343].
- Sampling goes through the same vLLM server as the eval (step 01, section 1).
- Halo says Mini's adapters are not served by any engine run yet, and adapter sync is refused for Mini (`agent-docs/models/inkling2.md#inkling-2-mini`). vLLM itself loads LoRA adapters with `--enable-lora --lora-modules name=path` and a request picks one by `model` name [V: https://docs.vllm.ai/en/latest/features/lora.html]. So there are two things to try, in this order.

### The serving test is step 02, T7
- Route 1 (adapter beside the hub release) or route 2 (merged weights) must have passed there. If neither did, there is no GRPO: stop here.
- The server for sampling is the one that route gives, with the chosen model.

## 2. If T7 passed

1. **Prompts:** 600 new generator prompts, `train` split, seeds 3000 and up, train nouns only, not in SFT (`make_prompts generator --seed-base 3000 --per-noun 3`, then 600 by seed 7). They carry `shape`, `colour_family` and `symmetric`, which the grader uses.
2. **Samples:** 8 per prompt at temperature 0.7 from the model the stage starts from, with the eval's messages, budget `<BUDGET>`, through `quick_eval.py --samples 8` (S14). About 4,800 answers, about $5 [U].
3. **Reward (no judge score in it):** `gate x (0.6 + 0.4 x composite_structure) x length`. `gate` is 0 when the checker fails, else 1 (`grade_item`). `length` is 1 up to 1,500 output tokens, falling in a straight line to 0.5 at 4,000. Round to 0.05.
   - Why a gate that multiplies: a sum lets an easy term carry a bad item. Summing fixed-weight rewards drifts toward the easiest one [V: https://aclanthology.org/2026.findings-emnlp.1586/], and combining rewards as a logical AND, "good in all measured properties", is the published alternative [V: https://arxiv.org/abs/2402.00742]. **I found no study that compares multiplying with adding head to head.** So this is a reasoned choice, not a proven one.
   - Why validity carries most of it: the structure score cannot tell a good item from a tidy blob (a red cube scores 0.73, `DECISIONS.md` Dec 5).
   - Why rounding: Halo's rank-based advantages keep near ties at full scale (`agent-docs/training-methods/grpo/offline.md#advantages`). Rounding turns noise-level gaps into exact ties, which get advantage 0.
4. **File:** `groups-train.jsonl` as in step 06, section 2d. Groups whose rewards are all equal are dropped (`drop_degenerate_groups: true`).
5. **Config** (keys from `offline.md#configuration`; starting values, not tuned):
```yaml
model_name_or_path: /mnt/halo/checkpoints/item-sft-full-merged
pad_token: "<|endoftext|>"
moe_balancing: none
use_peft: true
lora_dropout: 0.0
lora_target_modules: '.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear'
dataset: /mnt/halo/data/item-v1/groups-v1
advantage_method: quantile_norm
loss_type: dapo
kl_beta: 0.05
drop_degenerate_groups: true
max_prompt_length: 2048
max_completion_length: 4096
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
gradient_checkpointing_kwargs:
  use_reentrant: true
learning_rate: 5.0e-06
num_train_epochs: 1
generate_eval_examples: false
output_dir: /mnt/halo/checkpoints/item-grpo-v1
save_strategy: epoch
save_only_model: true
logging_steps: 1
report_to: none
```
   - `kl_beta: 0.05` keeps the model near the SFT model (`offline.md`, "What to watch"). With LoRA the reference is the merged base with the adapter off.
   - Length: GRPO has a bias that pushes answers longer, wrong ones most [V: https://arxiv.org/abs/2503.20783]. Halo's `dapo` weights by token count across the step, and our reward pays for short answers.
   - Run a 5-step smoke first (as T5).
6. **Launch:** `modal run --detach pipeline/modal_jobs/item_jobs.py::train --method grpo-offline --config /mnt/halo/configs/grpo-v1.yaml --timeout-min 240`. Inside: `python scripts/training/grpo/offline.py <config> --report_to=none`. About 2 hours, $10 [U].
7. **Rule:** the rule of step 08, task 8.7, against the model it started from. And the lead reads the 20 highest-reward samples before it counts: a high reward on a bad item means the reward has a hole.

## 2b. Where White Circle could serve (optional, never on the critical path)

- The $500 White Circle credit pays for policy checks at $0.0025 each. It buys no GPU time.
- If GRPO runs: one extra reward term from White Circle on each sample, written by Halo's own tool: `WHITECIRCLE_API_KEY=... halo run score-offline-grpo <training yaml> --input rows.jsonl --output scored.jsonl` with a `- source: whitecircle` entry under `rewards:` (`agent-docs/training-methods/grpo/rewards/whitecircle.md`, "Offline GRPO"). 4,800 samples are about $12 of that credit. `STATUS.md` records the organizers' answer that a single-turn generator scored by White Circle in offline GRPO qualifies for "Best use of White Circle".
- It would multiply into the reward as one more gate (a flagged sample scores 0), used in training only, never in the eval. It needs a policy that means something for item text (names and part labels), which the lead would have to define.
- Without GRPO: a one-off audit of the released training rows (about 5,000 checks, about $13 of that credit) could go in the writeup. It does not by itself make a prize entry.
- The key is typed by the lead. Neither use changes the schedule.

## 3. Why this is last

- It needs a serving path nobody has proven for Mini.
- Its reward rests on the structure score, the weakest part of our grader.
- LoRA plus RL on a small model can work cheaply (a 1.5B model, $9 [V: https://arxiv.org/abs/2504.15777]), but that was online RL with fresh rollouts every step. Ours would be one fixed batch.
- It is paid from the reserve only, after the lead's go.

| Task | Owner | Time | Cost [U] |
|---|---|---|---|
| Samples, groups, smoke, training, quick score | Agent, **on the lead's word, from the reserve** | 5 h wall | about $18 |
