# Step 09 (Stage 4): freeze, the official final table, cards, decision rows (cap $30)

**Goal.** One frozen model, scored by the official script (vLLM engine, one H100) on the three report seeds beside the base, with the data card, the contamination table and the DECISIONS rows ready for the lead to publish.
**Only this stage touches seeds 1 to 3 with a trained model.** The engine is the same one every earlier comparison used.
**Publishing is the lead's.** Agents prepare files. They do not push, upload publicly, post or set `final_review` (`AGENTS.md`, "How the work is recorded").

## 1. Tasks

### 9.1 Model freeze (Dec 9, 19:00 IST)
- The model that ships is the last one that won its rule: the winning thinking arm, then the full SFT run's chosen checkpoint, then that plus a kept preference adapter (or the extra-SFT arm).
- Write `TDP/data/frozen.json`: `{"model": "<path or thinkingmachines/Inkling-2-Mini>", "adapter": "<checkpoint path>", "budget": <BUDGET>, "batch_size": <B>, "frozen_at": "<time>"}`.
- Done check: the file exists and both paths exist on the volume.
- After this, nothing is trained for the entry. Seeds 1 to 3 are opened only now.

### 9.1b One adapter over the release (what the eval serves and what is published)
- SFT only: export the chosen checkpoint: `modal run pipeline/modal_jobs/item_jobs.py::export_adapter --adapter-dir <checkpoint> --output-dir /mnt/halo/adapters/item-final`. That folder is the released adapter and the `--lora-modules item=...` of the launch command (step 01, section 1).
- SFT plus a kept Stage 3 adapter: the second adapter was trained on the merged SFT weights, and a server applies one adapter per request. So the two are joined into one rank-32 adapter over the hub release (S16 `combine_adapters.py`: the sum of two low-rank updates is one update of rank 32), then exported the same way, and the server gets `--max-lora-rank 32`. Check before trusting it: its seed 0 score matches the Stage 3 score within the noise. If S16 or the export fails, the fallback is the merged weights (T7 route 2).
- Done check: `$ITEMS_DATA/evals/final-check-g0` (300 prompts, seed 0, `--model item`) agrees with the score that won.

### 9.2 The base model, seeds 1, 2, 3, once (official script, vLLM engine; about 15 to 20 minutes and $1.50 a seed [U])
- Seed 1 exists already: `$ITEMS_DATA/evals/final-base-g1-s1` is the budget run of step 01. Seeds 2 and 3, in the shell of step 01, task 1.1 (server up, `VLLM_SERVER_URL` and `VLLM_API_KEY` set):
```bash
PY="uv run -q --no-project --python 3.12 --with numpy python"
for s in 2 3; do
  $PY -m worlds.eval.run_item_eval --engine vllm --model thinkingmachines/Inkling-2-Mini --n 300 --split held_out \
    --gen_seed $s --seed $s --max_new_tokens <BUDGET> --temperature 0.7 --concurrency 48 --visual none \
    --out $ITEMS_DATA/evals/final-base-g$s-s$s
done
```
- The base is run **once**. These three folders are reused for every table. They do not depend on training, so they may run any time after the Stage 0 gate.
- Done check: three folders, each `summary.json` with `n` 300, the same `max_new_tokens`, `engine: vllm`.

### 9.3a The frozen model on seeds 1, 2, 3 (official script, vLLM engine; about 5 minutes and under $1 a seed [U])
The server is launched with the frozen adapter (step 01, section 1, with `--lora-modules item=/mnt/halo/adapters/item-final`). Then:
```bash
for s in 1 2 3; do
  $PY -m worlds.eval.run_item_eval --engine vllm --model item --n 300 --split held_out \
    --gen_seed $s --seed $s --max_new_tokens <BUDGET> --temperature 0.7 --concurrency 48 --visual none \
    --out $ITEMS_DATA/evals/final-tuned-g$s-s$s
done
```
- Same server build, budget, temperature and concurrency as the base's runs.
- Done check: three `summary.json` files, each with `n` 300.

### 9.3b The judges' rerun: write it down, and time it
- The eval command for the manifest (`finetune.eval_command`), changing only the model and the seed: `python -m worlds.eval.run_item_eval --engine vllm --model <served model name> --seed N --gen_seed N --n 300 --split held_out --max_new_tokens <BUDGET> --temperature 0.7 --concurrency 48 --visual none --out <dir outside the repo>`, with `VLLM_SERVER_URL` set. Its docstring holds the server launch command of step 01, section 1, the image name, the adapter's HuggingFace repo and how to fetch it to a folder, and every argument.
- `run.hardware`: `H100`. `run.minutes`: the measured total.
- Time one full pass on a fresh server: start, base on 3 seeds, ours on 3 seeds. It must fit 2 hours; the plan is about 70 to 85 minutes (step 01, section 4). Server start and adapter download must fit the 30 minutes allowed for everything else.
- A clean-checkout run of the command against the server on Dec 10 (AGENTS.md: it must also run at `base_commit`, install nothing, need no key, write outside the repo). Our key-protected Modal endpoint is ours only: the judges' own server needs no key, and the script must work with `VLLM_API_KEY` unset.
- **If the organizers refuse the 0.34 image:** step 01, section 1 has the fallback (the 1.3.0 image on B200 or B300 if it serves Mini, else `--engine transformers` with the true minutes).
- **Spare compute:** HuggingFace Jobs credits and Rupam's credits are not needed by this plan. They are there if a transformers fallback run of the base is ever wanted (about 7.5 to 10.5 hours a seed [U]; `hf jobs run --flavor h200 --timeout <hours>h ... public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- python -m worlds.eval.run_item_eval --engine transformers ...`, pattern in `human-docs/huggingface-jobs.md`; a job stops after 30 minutes unless `--timeout` is set [V]).

### 9.3 The headline table, and why 900 prompts are enough
`cd "$REPO" && uv run -q --no-project --python 3.12 python -m worlds.eval.compare_runs --report --base $ITEMS_DATA/evals/final-base-g1-s1 $ITEMS_DATA/evals/final-base-g2-s2 $ITEMS_DATA/evals/final-base-g3-s3 --tuned $ITEMS_DATA/evals/final-tuned-g1-s1 $ITEMS_DATA/evals/final-tuned-g2-s2 $ITEMS_DATA/evals/final-tuned-g3-s3 --out $ITEMS_DATA/training-data-plan/data/final-results.json`
- Per seed and pooled: valid rate, structure composite with its 95% interval, tokens per item, share at the cap, wall seconds, failures by code, by category.
- Tuned minus base, paired by prompt within each seed, pooled interval over the 900 prompts.
- Done check: `final-results.json` exists. Every number that will be written anywhere comes from this file (`AGENTS.md`: never write a number you did not measure).
- The target to state: valid rate 95% or more, clearly fewer tokens per item than the base, composite up with the interval above 0.
- **How sure the numbers are.**
  - One seed (300 prompts): a valid rate near 70% is known to about 5 points either way (95%: 1.96 x sqrt(0.7 x 0.3 / 300) = 5.2). Near 95% it is about 2.5 points.
  - Three seeds pooled (900 prompts): about 3 points either way at 70%, about 1.4 at 95%.
  - Why that is enough: the gap we expect between base and trained is 20 points or more (the base was 50% valid on its one 16-prompt run and about 74% in saved tries at 15k [M]; the target is 95%). And base and trained answer the same prompts, so the difference is taken prompt by prompt, which is tighter than comparing two separate rates.
  - What it cannot show: a gain of 2 to 3 points between two trained models. That is why a stage is kept only when its interval is above 0, and small gains are not claimed.
  - With money left in the reserve, 500 prompts a seed would tighten one seed to about 4 points at 70%. It changes nothing in the conclusion, so it is last in line.

### 9.4 General check (optional, about $10 to $20 [U]; the lead decides)
- The judges run their own. Ours is a small look for a drop: 100 questions from GSM8K's test split and 100 IFEval prompts, base against frozen, same sampling. Script S13 `general_check.py` (`scripts-to-write.md`).
- Why it matters here: we train very short thinking on item prompts, and fine-tuning on rows without reasoning can suppress valid reasoning elsewhere [V: https://arxiv.org/abs/2605.21127]. The replay rows are the guard (step 06).
- If it is not run: write "not measured" in the writeup. Never a guess.
- If it shows a drop of more than 5 points on either set: tell the lead. Options: raise the replay share and retrain the full run (from the reserve), or ship and state it.

### 9.5 Dataset card (agent drafts, lead edits)
File: `TDP/data/cards/dataset-README.md`. Metadata block first [V: https://huggingface.co/docs/hub/datasets-cards]:
```yaml
---
pretty_name: <name the lead picks>
license: apache-2.0
language:
- en
task_categories:
- text-generation
tags:
- 3d
- synthetic
size_categories:
- 1K<n<10K
---
```
Sections, in this order (what a datasheet should cover: why the set exists, what is in it, how it was collected, what it is for [V: https://arxiv.org/abs/1803.09010]):
1. What it is, and the line "for the White Circle Halo Competition, trained with Halo".
2. The task and the row format (the example row of step 06).
3. Counts: by prompt style, maker, category, score, split.
4. How prompts were made: generator code, the lead's CSV, CSV nouns named by `mistral-large-4-0`.
5. Makers: every provider, exact model id and route, with row counts.
6. Picking: Claude Opus judged renders blind, a 1 to 5 score used only to pick. GPT-6 Sol scored Mini's own tries. No judge words are in the data.
7. What Claude did and did not do: wrote the code, the filters and the format text; judged; wrote no row. The system text and its one example item come with the code and are input, never a target.
8. Checks: the checker, token caps, dedup, the held-out rule with the blocklist, the hit table, the contamination table.
9. Replay rows: source, share, why.
10. Negatives: where the rejected answers come from.
11. Known limits: the Mistral share, one judge, the structure score cannot judge looks, CSV prompts are odd.
12. Licences: ours Apache-2.0; UltraChat MIT; each maker's terms allow the use (`competition/PLAN.md`, "Who may generate what").
Done check: every number in the card is in `selection-report.json`, `contamination.json` or `final-results.json`.

### 9.6 DECISIONS rows (agent drafts into `competition/DECISIONS.md`, the lead commits)
The list is in `PLAN.md` section 10. Each row: date, who (the lead, and the agent and model), what, why, what it replaces. Same commit as the change it records.

### 9.7 Hand-over to the lead (commands at the end, the lead runs them)
- Stage: the new code under `worlds/data/`, tests, `competition/DECISIONS.md`, `competition/BENCHMARKS.md` (the numbers with links), the manifest fields.
- Check before staging: `cd "$REPO" && git diff --cached | grep -i -E "hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|api_key\s*=" ; echo "exit $?"` prints `exit 1` (nothing found).
- No file over 10 MB goes into the repo (`AGENTS.md`). Data and checkpoints are linked, not committed.
- The lead signs, commits, pushes, uploads to HuggingFace and sets the repos public.

## 2. If it fails

| Problem | Fix |
|---|---|
| A report-seed run of the tuned model is slow | A few answers ran to the cap. Let it finish. Report the wall time and the share at the cap |
| Tuned gain is much smaller on seeds 1 to 3 than on seed 0 | Report it as it is. Do not go back and retune: that would be tuning on the test (`AGENTS.md`, "What disqualifies") |
| A number in a card is not in a results file | Remove it |

## 3. Stop and ask

- Before 9.2: the lead confirms the freeze.
- Anything public.

| Item | Owner | Time | Cost [U] |
|---|---|---|---|
| 9.1, 9.1b freeze, one adapter, check on seed 0 | Lead decides, agent runs | 40 min | $2 |
| 9.2 base, seeds 2 and 3 (seed 1 exists) | Agent | 40 min | $3 |
| 9.3a frozen model, three seeds | Agent | 20 min | $2 |
| 9.3b one timed full pass on a fresh server | Agent | 1.5 h | $6 |
| 9.3 table | Agent | 10 min | 0 |
| 9.4 general check | Agent, on the lead's word | 2 h | $10 to $20 (from the reserve) |
| 9.5, 9.6 | Agent drafts, lead edits | 2 h | 0 |
| 9.7 | **Lead** | 1 h | 0 |
| **Stage 4 total** | | | **about $13 (cap $30)** |

**Gate:** report the final table and total spend. The lead decides what is published.

Links: `SUBMIT-CHECKLIST.md`, `AGENTS.md` ("The submission", "Before the final submission"), `competition/SUBMISSION.md`, `competition/submission.yaml`.
