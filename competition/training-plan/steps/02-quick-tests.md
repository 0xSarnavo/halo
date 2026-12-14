# Step 02 (Stage 0): quick tests before any real training (about $7)

**Goal.** Remove the unknowns the rest of the plan hangs on. Each test has one question and one "done" check.
**Needs first:** `pipeline/modal_jobs/item_jobs.py` (script S11 in `scripts-to-write.md`), and E2 and E3 for T7. The eval path and the budget test are in step 01. Stage 0 is step 01 plus this step, cap $15.

## T3. How Mini's chat template writes thinking (CPU, cents)

- **Question.** Which message key carries thinking, and what does a rendered training row look like?
- **What I read [V]:** the hub file `chat_template.jinja` of `thinkingmachines/Inkling-2-Mini` reads only `message.reasoning_content` for the assistant's thinking. The assistant turn opens with `<|message_model|>`, the thinking part opens with `<|content_thinking|>` and closes with `<|end_message|>`, the turn ends with `<|content_model_end_sampling|>`. Halo's own docs name the same key (`agent-docs/data/dataset-formats.md`, "Preference (DPO/SMPO)": a reply is empty when "it holds only reasoning (`reasoning_content` or `thinking` chunks)"). T3 confirms it on the pinned snapshot on our volume (revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`).
- **Command:**
```bash
cd "$REPO"
modal run pipeline/modal_jobs/item_jobs.py::render --out /mnt/halo/data/item-v1/t3-render.txt
modal volume get halo-runs data/item-v1/t3-render.txt $ITEMS_DATA/training-data-plan/data/
```
  The job (spec in S11) loads the tokenizer, builds one conversation three ways and writes each render, with special tokens kept:
  1. assistant turn with `reasoning_content` and `content`, other turns without the key;
  2. the same, with `"reasoning_content": null` on the system and user turns;
  3. assistant turn with `content` only.
  It also renders way 1 with `reasoning_effort="medium"`, and prints the token count of the system text plus the user turn.
- **Done check:** `grep -c "<|content_thinking|>" $ITEMS_DATA/training-data-plan/data/t3-render.txt` is at least 2, renders 1 and 2 are identical, and the file's last line reads `prompt_tokens=<number>`.
- **Decide from it:**
  - renders 1 and 2 identical: every message in every file carries the same three keys (`role`, `content`, `reasoning_content`), with `null` where there is no thinking. This keeps the column type the same across files.
  - renders differ: only assistant turns carry the key.
  - `prompt_tokens` goes into `TDP/data/token-facts.json`. It sets `max_prompt_length` in step 08.
- **If it fails:** the template raises on an unknown key or a null: use way 1. The tokenizer does not load: check `HF_HOME=/mnt/halo/hf` and the snapshot on the volume (`modal run pipeline/modal_jobs/prefetch_inkling.py`).

## T4. SFT smoke on our own rows (GPU, about 15 minutes, about $1.50)

- **Question.** Do our rows load, render and train in Halo 1.3.0 on one H200?
- **Needs:** 60 rows in the SFT shape (step 06, section 1) from any existing maker rows, built with `build_files.py --limit 60`, put on the volume as a dataset folder (step 06, task 6.4).
- **Config** `/mnt/halo/configs/t4-sft-smoke.yaml`: the arm P config of step 07 with `max_steps: 6`, `save_strategy: steps`, `save_steps: 6`, `eval_strategy: "no"`, `log_decoded_samples: true`, `output_dir: /mnt/halo/checkpoints/t4-sft-smoke`.
- **Command:** `cd "$REPO" && modal run pipeline/modal_jobs/item_jobs.py::train --method sft --config /mnt/halo/configs/t4-sft-smoke.yaml --timeout-min 40`
- **Done check:** exit code 0, `modal volume ls halo-runs checkpoints/t4-sft-smoke/checkpoint-6` lists `adapter_model.safetensors`, and `checkpoints/t4-sft-smoke/log/train_sample.txt` (fetch it) shows `<|message_model|><|content_thinking|>Parts:` followed by the item.
- **If it fails:**
  - "missing the ['test'] split": the dataset folder has no `test` split (step 06, task 6.4).
  - a type error on the `prompt` column: messages differ in keys. Use the T3 decision.
  - rows dropped as over length: the log says how many. Check `max_length: 8192` and the token caps.
  - `assistant_message_template` error: it must be exactly `<|message_model|>` (`examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`).

## T5. Merge the adapter, then SMPO and DPO smokes (GPU, about 40 minutes, about $3)

- **Question.** Can the next stage start from the SFT adapter? Halo documents one route: fold the adapter into the weights with `scripts/after_training/merge_peft_adapters.py`, then train a fresh adapter on the merged checkpoint (`agent-docs/optimization/peft.md#merging-adapters`, `agent-docs/reference/scripts-reference.md`). With LoRA, DPO's reference is the base with the adapter off (`agent-docs/training-methods/preference/dpo.md#reference-model`), so the base must be the merged SFT model.
- **Commands:**
```bash
cd "$REPO"
modal run pipeline/modal_jobs/item_jobs.py::merge --adapter-dir /mnt/halo/checkpoints/t4-sft-smoke/checkpoint-6 \
  --output-dir /mnt/halo/checkpoints/t5-merged
modal run pipeline/modal_jobs/item_jobs.py::train --method smpo --config /mnt/halo/configs/t5-smpo-smoke.yaml --timeout-min 40
modal run pipeline/modal_jobs/item_jobs.py::train --method dpo  --config /mnt/halo/configs/t5-dpo-smoke.yaml  --timeout-min 40
```
  The merge job runs, in `/workspace`: `python scripts/after_training/merge_peft_adapters.py --adapter_dir <adapter> --output_dir <merged> --device_map auto` [L: the script's own help text].
  The two smoke configs are the SMPO and DPO configs of step 08 with `model_name_or_path: /mnt/halo/checkpoints/t5-merged`, `max_steps: 5`, `save_strategy: "no"`, `eval_strategy: "no"`, on 20 pairs built with `build_files.py --pairs --limit 20`.
- **Done check:** the merge leaves `config.json` and `model*.safetensors` in `checkpoints/t5-merged`. Each smoke exits 0 and its `log/run.log` shows 5 loss lines. The log's peak memory line is under 125 GiB.
- **If it fails:**
  - merge refuses the adapter: read the message. `peft.md` lists the refusals. Ask the lead. Stage 2 is then at risk.
  - merge runs out of host memory: the job needs about 120 GB of RAM (`memory=131072` in the Modal function), or `--device_map auto` is missing.
  - SMPO or DPO out of memory: set `max_length: 3072` and keep pairs whose two answers are each under 1,500 tokens.
  - DPO spends minutes generating at eval: `generate_eval_examples: false` is missing (its default is `True`, `configuration-reference.md#other-script-arguments`).
  - one of the two fails and the other runs: continue with the one that runs. Step 08 says how.
- Keep `checkpoints/t5-merged` for T7. Remove it after T7: `modal volume rm -r halo-runs checkpoints/t5-merged` (53 GB). [U: check `modal volume rm --help` for the exact flag]

## T7. Can our trained adapter be served on vLLM? (GPU, about 40 minutes, about $3) **The official path for our model depends on this.**

- **Question.** The official eval calls a vLLM server (step 01, section 0). Can that server serve our LoRA adapter over the release?
- **What is known.** Halo documents the route for Inkling 2 (`agent-docs/models/inkling2.md`, "Serving a saved adapter"): write the saved adapter in the engine's layout with `halo run export-engine-adapter --adapter_dir <run>/checkpoint-N --output_dir <folder>`; launch the server on the release with `--enable-lora`, `--max-lora-rank` at least the adapter's rank and, for attention adapters, `--lora-target-modules qkvr wo_ud`; load it at start (`--lora-modules name=path`) or at run time (`POST /v1/load_lora_adapter` with `lora_name` and `lora_path`); a request names the adapter as its model. That section was written from Inkling-2-Small. The Mini section of the same page says no engine run has served Mini's adapters and adapter sync is refused for it. vLLM's own docs give the same flags [V: https://docs.vllm.ai/en/latest/features/lora.html]. So this may fail, and there are two routes, in order.
- **Route 1, the adapter beside the release** (what the eval's launch command uses):
  1. `modal run pipeline/modal_jobs/item_jobs.py::export_adapter --adapter-dir /mnt/halo/checkpoints/t4-sft-smoke/checkpoint-6 --output-dir /mnt/halo/adapters/t4-engine` (runs `halo run export-engine-adapter --adapter_dir <a> --output_dir <o>` in `/workspace`; the output folder must not exist).
  2. `INKLING_LORA="item=/mnt/halo/adapters/t4-engine" modal deploy pipeline/modal_jobs/serve_inkling_mini.py` after edit E3: with `INKLING_LORA` set, `serve_command()` adds `--enable-lora --max-lora-rank 16 --lora-target-modules qkvr wo_ud --lora-modules <value>`.
  3. In the shell of step 01, task 1.1: `uv run -q --no-project --python 3.12 --with numpy python -m worlds.eval.run_item_eval --engine vllm --model item --n 20 --split held_out --gen_seed 0 --seed 0 --max_new_tokens 4000 --temperature 0.7 --concurrency 20 --visual none --out $ITEMS_DATA/evals/t7-route1`
  4. The base still answers on the same server: the same line with `--model thinkingmachines/Inkling-2-Mini --out $ITEMS_DATA/evals/t7-route1-base`.
- **Route 2, merged weights** (if route 1 is refused): `INKLING_MERGED_DIR=/mnt/halo/checkpoints/t5-merged modal deploy pipeline/modal_jobs/serve_inkling_merged.py` (script S15: a copy of the serve script that serves a merged folder, no `--revision`, speculative decoding off, app name `halo-inkling-merged`), then the line of point 3 with `VLLM_SERVER_URL` set to the new app's URL, `--model item --out $ITEMS_DATA/evals/t7-route2`.
- **Done check:** 20 replies come back and `summary.json` shows a valid rate above 0. The 6-step adapter is nearly the base, so a valid rate near the base's is the expected result. Write the route that worked, and the minutes for the server to come up, into `TDP/data/tests.md`.
- **What each outcome means:**
  - Route 1 works: the official eval serves base and ours from one server. The released adapter is the exported folder.
  - Only route 2 works: ours is released as merged weights (about 53 GB) and the eval's launch command serves that folder for our model. Two server starts in the judges' 2 hours. Tell the lead.
  - Neither works: our model can only run through `--engine transformers` (fast for short answers, about 1 hour a seed [U]), while the base runs on vLLM. That mixes engines in the headline table. **Stop and ask the lead** (and it is one more question for the organizers).
- After the test: `modal app stop halo-inkling-mini` (and `halo-inkling-merged`).

## T2. Base at another reasoning level (optional, only on the lead's word)

- The step 01 base command on 100 prompts with `--reasoning_effort medium`, then `low` (E2 passes it in the request). About $0.50 each [U]. [U: check the server applies the level, by comparing tokens per item]
- It only matters if the lead ever wants a lower level for both models (step 01, section 5). Default: skip.

## T6. Blind judging of the probe set (no GPU, about 230 Claude calls, about 1 hour)

- **Question.** How good is each maker? Today only Mistral (3.24), Muse (3.23) and Luna (3.04) have scores [M].
- **Command** (the existing judge, from `HP`):
```bash
cd "$REPO"
python3 -c "
import json
P=json.load(open('$ITEMS_DATA/item-probe/prompts.json'))
open('$ITEMS_DATA/item-probe/prompts-objects.jsonl','w').write(''.join(json.dumps(p)+chr(10) for p in P if p['category'] not in ('terrain','terrain_item')))"
SUBS_CLAUDE_DAILY=4000 uv run -q --no-project --python 3.12 --with numpy python -m pipeline.csv_rebuild.judge_candidates \
  --prompts $ITEMS_DATA/item-probe/prompts-objects.jsonl --out $ITEMS_DATA/item-probe/judge \
  --cand mistral=$ITEMS_DATA/item-probe/mistral --cand muse=$ITEMS_DATA/item-probe/meta \
  --cand sol=$ITEMS_DATA/item-probe/codex --cand luna=$ITEMS_DATA/item-probe/codex-luna \
  --cand glm=$ITEMS_DATA/item-probe/glm-5.4 --tag opus-a --workers 3
SUBS_CLAUDE_DAILY=4000 uv run -q --no-project --python 3.12 --with numpy python -m pipeline.csv_rebuild.judge_candidates \
  --prompts $ITEMS_DATA/item-probe/prompts-objects.jsonl --out $ITEMS_DATA/item-probe/judge \
  --cand deepseek=$ITEMS_DATA/item-probe/deepseek-v4-pro --cand qwen27=$ITEMS_DATA/item-probe/qwen3.8-27b \
  --cand qwenmax=$ITEMS_DATA/item-probe/qwen4-max --cand small=$ITEMS_DATA/item-probe/inkling-small \
  --cand mistral=$ITEMS_DATA/item-probe/mistral --tag opus-b --workers 3
```
  Two calls of five makers each, because the judge labels pictures A to H at most. Mistral is in both, so the two calls share a yardstick. Never pass a `comparison-*` folder.
- **Done check:** `wc -l $ITEMS_DATA/item-probe/judge/judge-opus-a.jsonl $ITEMS_DATA/item-probe/judge/judge-opus-b.jsonl` shows 113 and 113.
- **Result:** mean score and share of 4 or 5 per maker, into `TDP/data/maker-table.md`. It picks the third maker for step 04 and feeds the maker cap.
- **If it fails:** a Claude usage limit: the guard rests and the run resumes when started again (judged ids are skipped). Missing prompts for Qwen4-Max (245 of 300 done): the judge skips what is not there unless `--complete` is passed. Leave it off.
- The judge's words stay in `$ITEMS_DATA/item-probe/judge/`. Only the scores are read later.

## Stage 0 gate

T3, T4, T5, T7 and step 01 are read. Write the answers into `TDP/data/token-facts.json` and `TDP/data/tests.md`. One message to the lead: the eval budget, the minutes per seed against the 2-hour limit, which trainers run, whether our adapter can be served on the official path, and the spend so far (PLAN.md section 6). **Wait for the lead's go before Stage 1 spends anything.**

| Test | Owner | Time | Cost [U] |
|---|---|---|---|
| T3 | Agent | 15 min | cents |
| T4 | Agent | 30 min | $1.50 |
| T5 | Agent | 60 min | $3 |
| T7 | Agent | 40 min | $3 |
| T6 | Agent runs, Opus picks | 60 min | Claude calls, no cash |
| T2 | Agent, on the lead's word | 30 min | $1 |
