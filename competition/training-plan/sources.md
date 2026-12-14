# Sources, and what was checked

Dec 7, 2026. Three levels:
- **V, read this session.** I fetched the page myself and the claim below is what I saw on it. For papers this is the abstract page unless a section is named.
- **L, local.** A file in this checkout.
- **Not re-read.** From the step 1 research pass only. Nothing in the runbook rests on these.

## 1. Papers and docs read this session (V)

| Source | What I confirmed | Used for |
|---|---|---|
| Tülu 3, https://arxiv.org/abs/2411.15124 (full text at /html/, Tables 11 and 20, sections 2.3 and 5.3) | Trains with SFT, DPO and RL with verifiable rewards. Length-normalised DPO throughout. Preference data mixes answers from its own SFT model with outside data, and adding the own-model data improved DPO. More unique prompts improve DPO; prompts unused in SFT did slightly better than reused ones. SFT: LR 5e-6, 2 epochs, batch 128. DPO: LR 5e-7, beta 5, 1 epoch (8B, full fine-tuning) | Stage order, own-model data, epochs |
| Likelihood displacement, https://arxiv.org/abs/2410.08847 | DPO can lower the preferred answer's likelihood; driven by pairs with similar hidden embeddings; refusal rate fell from 74.4% to 33.4%; filtering such pairs helps | Care with DPO on near-identical pairs |
| DPO-Positive, https://arxiv.org/abs/2402.13228 | Standard DPO can reduce the likelihood of preferred examples, most where the edit distance between the two answers is low | Same |
| IRPO, https://arxiv.org/abs/2404.19733 | DPO plus an NLL term "which we find to be crucial"; GSM8K 55.6% to 81.6% with Llama-2-70B-Chat | The SFT anchor in DPO and SMPO |
| Rejection-sampling fine-tuning, https://arxiv.org/abs/2308.01825 | More distinct reasoning paths help; log-linear relation of data to performance; LLaMA-7B from 35.9% (SFT) to 49.3% on GSM8K with samples from several models | Up to 2 items per prompt, several makers |
| ReST-EM, https://arxiv.org/abs/2312.06585 | Sample from the model, filter by binary feedback, fine-tune, repeat a few times; beats fine-tuning on human data alone. (Overfitting note: not in the abstract, not confirmed) | Own filtered samples as data |
| Rejection sampling to Reinforce, https://arxiv.org/abs/2504.11343 | Training only on positively rewarded samples is competitive with GRPO and PPO; GRPO's main advantage is discarding prompts whose answers are all wrong | Why GRPO is optional |
| Small models and strong reasoners, https://arxiv.org/abs/2502.12143 | Models of 3B or less do not consistently gain from long reasoning or bigger teachers; mixing long and short helps. No numbers in the abstract | Short thinking for a small student |
| On-policy, negative gradients, https://arxiv.org/abs/2404.14367 | Sampling from the current model, or pushing down some answers, beats offline and maximum-likelihood objectives | The model's own failures as rejected answers |
| SCoRe, https://arxiv.org/abs/2409.12917 | SFT on offline correction traces suffers from distribution mismatch or behaviour collapse | Mini's rebuild rows wait |
| PLUM, https://arxiv.org/abs/2406.06887 | Preference data from the model's own samples labelled by tests; up to +4.8% on standard code benchmarks, +11.8% on LiveCodeBench, also on models already SFT-trained | Checker-labelled pairs |
| KTO, https://arxiv.org/abs/2402.01306 | Learns from a binary good or bad signal; matches or exceeds preference methods from 1B to 30B. Nothing on imbalance in the abstract | Why KTO was considered |
| Dr. GRPO, https://arxiv.org/abs/2503.20783 | GRPO has an optimisation bias that increases response length, especially for incorrect outputs | Length in the GRPO reward |
| DAPO, https://arxiv.org/abs/2503.14476 | Four techniques for large-scale RL; 50 points on AIME 2024 with Qwen2.5-32B. The techniques are not named in the abstract | Background for Halo's `dapo` loss |
| LUFFY, https://arxiv.org/abs/2504.14945 | Mixing off-policy demonstrations with on-policy rollouts needs policy shaping by regularised importance sampling; +6.4 average over six math benchmarks | Why teacher groups are not trained on as they are |
| Tina, https://arxiv.org/abs/2504.15777 | LoRA during RL on a 1.5B model; 43.33% on AIME24; $9 | LoRA plus RL can be cheap |
| MLLM-as-a-Judge, https://arxiv.org/abs/2402.04788 | Multimodal judges agree with people on pair comparison, and diverge on scoring and batch ranking | Opus scores only pick within a prompt |
| Panel of judges, https://arxiv.org/abs/2404.18796 | A panel of smaller models beats one large judge, with less bias, over 7x cheaper | Limit: we have one judge |
| Reasoning without thinking, https://arxiv.org/abs/2504.09858 | With tokens controlled, skipping thinking beats thinking on seven datasets (51.3 against 28.9 at 700 tokens on one) | Short thinking |
| TokenSkip, https://arxiv.org/abs/2502.12067 | 40% fewer reasoning tokens (313 to 181) for under 0.4% drop on GSM8K with Qwen2.5-14B | Reasoning can be much shorter |
| Elastic Reasoning, https://arxiv.org/abs/2505.05315 | Separate budgets for thinking and solution, so the answer is not cut | Background for the budget choice |
| Concise reasoning by RL, https://arxiv.org/abs/2504.05185 | RL can cut response length while keeping accuracy. No percentages in the abstract | Length term |
| Self-planning code generation, https://arxiv.org/abs/2303.06689 | Plan then code: up to +25.4% relative Pass@1 over direct generation, +11.9% over chain of thought | The Parts line as the plan |
| Deduplication, https://arxiv.org/abs/2107.06499 | Over 4% of standard validation sets overlap training data; deduplicated models emit memorised text ten times less | Dedup |
| Rephrased contamination, https://arxiv.org/abs/2311.04850 | String matching misses paraphrased test items; 8 to 18% of HumanEval overlaps pre-training sets | Near names in the blocklist |
| Data ordering, https://arxiv.org/abs/2405.07490 | Ordering easy to hard gave a slight gain over random shuffling on Mistral-7B and Gemma-7B | No curriculum (small effect). The step 1 note "order rarely matters" was too strong |
| LoRA learns less and forgets less, https://arxiv.org/abs/2405.09673 | LoRA underperforms full fine-tuning on the target, and keeps more of the base model's other abilities | Forgetting risk is lower with LoRA |
| Reasoning-trace collapse, https://arxiv.org/abs/2605.21127 | Ordinary SFT on rows without reasoning traces can rapidly suppress valid reasoning traces; answer-only metrics hide it; loss masking mitigates | **Gap filled:** answer-only rows can hurt reasoning. Reason for replay rows with Mini's own thinking |
| General data rebuilt from the base model, https://arxiv.org/abs/2506.09428 | Mixing a general set made from the base model's own instruction distribution with domain data keeps general ability better than public SFT sets. No numbers in the abstract | Replay rows from Mini's own answers |
| Replay improves fine-tuning, https://arxiv.org/abs/2603.04964 | Replaying generic data during fine-tuning can improve the target task: up to 1.87x data efficiency; +4.5% and +2% at 8B | Replay is not a cost |
| Replay ratios, https://arxiv.org/abs/2510.11842 | Studies replay ratios and says a best configuration exists. **No percentage in the abstract** | **Gap not filled:** no verified number for the replay share |
| Transforming and combining rewards, https://arxiv.org/abs/2402.00742 | Log-sigmoid of centred rewards; the sum of transformed rewards is the probability the output is good in all measured properties (a logical AND); less reward hacking than the untransformed sum | **Gap partly filled:** an AND-style combination has support |
| Aggregation-induced reward hacking, https://aclanthology.org/2026.findings-emnlp.1586/ | Fixed-weight sums of several rewards drift toward the easiest dimension | Same |
| Datasheets for Datasets, https://arxiv.org/abs/1803.09010 | A datasheet records purpose, contents, collection and suited uses | Dataset card sections |
| TRL DPO trainer, https://huggingface.co/docs/trl/dpo_trainer | Columns `prompt`, `chosen`, `rejected`; `loss_type` values include `sigmoid`, `sft`, `sigmoid_norm`; several can be combined with `loss_weights`; `beta` default 0.1; `learning_rate` default 1e-6; tip: adapters use about 1e-5; a loaded `PeftModel` can be trained further by passing it without `peft_config` | DPO config |
| PEFT LoRA guide, https://huggingface.co/docs/peft/developer_guides/lora | `merge_and_unload()` folds adapter weights into the base and returns a standalone model; `LoraConfig` defaults `r=8`, `lora_alpha=8` | Merging between stages |
| vLLM LoRA, https://docs.vllm.ai/en/latest/features/lora.html | `--enable-lora`, `--lora-modules name=path`, `--max-lora-rank`, `--lora-target-modules`; a request picks an adapter by `model`; `POST /v1/load_lora_adapter`; runtime loading needs `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` | The eval's launch command (step 01), step 02, T7 |
| Modal timeouts, https://modal.com/docs/guide/timeouts | Default 300 seconds, 1 second to 24 hours, set with `timeout=` | Step 01 |
| Modal CLI, https://modal.com/docs/reference/cli/volume and /run | `modal volume put VOLUME LOCAL [REMOTE]` with `--force`; `modal volume get VOLUME REMOTE [LOCAL]`; `modal volume ls`; `modal run FUNC_REF` with `file.py::name`; `--detach` | Every step |
| HF Jobs (spare compute only), https://huggingface.co/docs/huggingface_hub/guides/jobs | `hf jobs run` with an image and a command; default timeout 30 minutes, `--timeout` such as `2h`; `h200` $5.00 an hour (141 GB), `rtx-pro-6000` $2.75; volumes for buckets and local folders; a job's outputs must go to a mounted volume; `hf jobs wait`, `hf jobs ls`; `sync_bucket` to pull a bucket folder back | Spare: a transformers fallback run, step 09, task 9.3b |
| HF dataset cards, https://huggingface.co/docs/hub/datasets-cards | README metadata block with `license`, `language`, `pretty_name`, `tags`, `task_categories` | Step 09 |
| Mini's chat template, https://huggingface.co/thinkingmachines/Inkling-2-Mini/raw/main/chat_template.jinja | Reads `message.reasoning_content`; `<|message_model|>`, `<|content_thinking|>`, `<|end_message|>`, `<|content_model_end_sampling|>`; `reasoning_effort` levels map to numbers, default 0.9 | Row shape. Re-confirmed on our pinned snapshot in step 02, T3 |
| Mini's model card, https://huggingface.co/thinkingmachines/Inkling-2-Mini | Apache 2.0; "Setting reasoning effort to its minimum does not fully disable reasoning" | No "no thinking" arm |

## 2. The three gaps from step 1

| Gap | Result |
|---|---|
| Do reward terms multiply or add? | **No head-to-head study found.** Support for an AND-style combination (2402.00742) and a warning about fixed-weight sums (EMNLP 2026 Findings 1586). The gate that multiplies in step 10 is a reasoned choice |
| What share of replay rows in SFT? | **No verified number.** Direction is supported (2506.09428, 2603.04964). The 6% in step 06 is my choice and is marked unverified |
| Do answer-only rows hurt reasoning? | **Yes, verified** (2605.21127): fine-tuning on rows without reasoning traces can rapidly suppress valid reasoning. Replay rows keep Mini's own reasoning in the mix |

## 3. Local sources (L)

- Halo formats and methods: `agent-docs/data/dataset-formats.md`; `agent-docs/training-methods/sft.md`, `preference/README.md`, `preference/dpo.md`, `preference/smpo.md`, `preference/kto.md`, `grpo/offline.md`, `distillation/self-distillation.md`; `agent-docs/models/inkling2.md`; `agent-docs/optimization/peft.md`; `agent-docs/reference/configuration-reference.md`, `scripts-reference.md`, `checkpoints.md`; `human-docs/modal.md`, `human-docs/whitehalo.md`.
- Halo code read: `halo/data/sources/paths.py`, `halo/data/sources/loading.py`, `scripts/after_training/merge_peft_adapters.py`, `scripts/cli_arguments.py`, `scripts/before_training/deduplicate_dataset.py`.
- Serving a saved Inkling 2 adapter on vLLM: `agent-docs/models/inkling2.md`, "Serving a saved adapter" (`halo run export-engine-adapter`, `--enable-lora`, `--max-lora-rank`, `--lora-target-modules qkvr wo_ud`, `/v1/load_lora_adapter`), written from Inkling-2-Small; the Mini section says no engine run has served Mini's adapters.
- The eval's rerun rules: `SUBMIT-CHECKLIST.md`, "Rerun environment" (2 hours on vLLM, `VLLM_SERVER_URL`, the launch command, the 1.3.0 vLLM image, `run.hardware`).
- HuggingFace Jobs with Halo images: `human-docs/huggingface-jobs.md` (image names, `--flavor h200`, `--secrets HF_TOKEN`, `-v hf://buckets/<user>/halo-runs:/outputs`, `hf buckets create`, the `job.write` permission).
- White Circle reward term: `agent-docs/training-methods/grpo/rewards/whitecircle.md`.
- Recipes: `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`, `examples/preference/gptoss/smpo-gptoss-20b-tulu3-prefmix-ep.yaml`, `examples/preference/muse_glimmer/dpo-muse-glimmer-30b-tulu3-prefmix.yaml`.
- Our code: `worlds/eval/run_item_eval.py`, `worlds/eval/generate.py`, `worlds/items/checks.py`, `worlds/items/guide.py`, `worlds/gen/item_prompts.py`, `worlds/gen/item_teach.py`, `worlds/gen/teach.py`, `pipeline/modal_jobs/eval_items.py`, `pipeline/modal_jobs/smoke_inkling.py`, `pipeline/modal_jobs/serve_inkling_mini.py`, `pipeline/csv_rebuild/*.py`, `pipeline/csv_rebuild/*.sh`, `pipeline/mini/phases.py`.
- Rules: `AGENTS.md`, `competition/{PLAN,DECISIONS,BENCHMARKS,SUBMISSION}.md`, `SUBMIT-CHECKLIST.md`, `STATUS.md`, `CLAUDE.md`.

## 4. Unverified items in the runbook (all marked [U] where they appear)

- Every time and cost estimate. The key ones: about 21 base answers a minute on one H100 at a 16k cap (the lead's figure from today's runs), so 15 to 20 minutes a base seed; and about 5 minutes a seed for our model. Step 01 and step 09, task 9.3b measure them.
- **Which vLLM image the judges' rerun may use.** "The 1.3.0 vLLM image" for Inkling 2 is `vllm-0.1.dev25249`, which per `pipeline/modal_jobs/serve_inkling_mini.py` cannot serve Mini; the plan uses `vllm-0.34.0rc1.dev1133`. The lead is asking the organizers. That the competition README moved Inkling 2 to 0.34 on Dec 6 is the lead's note; I did not read that README.
- Token counts at 2.5 characters per token. Step 03, task 3.3 measures them.
- That Halo 1.3.0 in the Modal image accepts everything the checkout's docs describe (the docs are at the newer tip): list-valued `loss_type` with `loss_weights`, message columns with mixed keys, `log_decoded_samples`. Step 02 tests each.
- That `merge_peft_adapters.py` works on a Mini attention adapter. Step 02, T5 tests it.
- Learning rates for LoRA in DPO, SMPO and the extra SFT arm; the caps (15 per noun, 60% per maker, 33% long CSV, 6% replay); the reward weights in step 10.
- `modal app logs`, `modal volume rm -r`, the Sonnet model id, the pytest command: check each with `--help` or on first use.
- On HF Jobs: that `python` is on the path in the Halo image under HF's runner, `hf jobs logs`, and that `--secrets HF_TOKEN` is needed for a public model and one's own bucket (Halo's guide passes it).
- The size of the selection effect from deciding everything on seed 0 ("a few points" on seed 0 itself is my estimate).
- The endpoint's price ($0.003 an item at 16k is the lead's figure; today's Modal bill is consistent with it) and that the server honours a per-request `seed` and a `reasoning_effort` field.
- That `export_engine_adapter.py` accepts a Mini adapter, and that vLLM serves it or a merged checkpoint (step 02, T7). Halo's page says no engine run has served Mini's adapters.
- `modal billing report --for today --json`: taken from `pipeline/ops/modal_cost_alerts.py`, which runs it today.

## 5. From the step 1 research pass, not re-read (not relied on)

arXiv 2501.17161, 2404.10719, 2405.00675, 2306.13649, 2502.03387, 2501.19393, 2509.24203, 2510.01161, 2605.17570, 2507.08794, 2401.04092, 2503.04697, 2502.18600, 2506.10987, 2505.13417, 2403.08763, 2005.14165, 2405.00732, 2310.16787, 2203.14465, 2207.10397. The public dataset pages in `questions.md` section 4 were read by that pass, not by me. Since the lead's Dec 8 decision, the scrape "allowed" list (licenses vetted in `runs/scrape/02-datasets/datasets.jsonl`) may be converted to `item.v1` rows with `source`+`license` per row; "skip"/"ask" datasets stay out.
