# Step 00: setup, paths, rules

Read this first. Every later step assumes it. This runbook lives in `competition/training-plan/` (a team file); the run scripts are in `pipeline/`, and the data stays out of git under `$ITEMS_DATA`. Setup for a new teammate: `competition/RUPAM.md`.

Files named without a path that are not in the repo (`SUBMIT-CHECKLIST.md`, `STATUS.md`, `CREDITS.md`, `questions.md`) are the lead's private notes: ask the lead when a step needs one.

## Rules (they bind every step)

1. **Every row names its maker, Claude models included** (lead's decision Dec 8, `competition/DECISIONS.md`). No agent edits, rewords, fixes or invents an item, a Parts line, a thinking text or a prompt — rows come from the named makers, prompts from our generator code or a named model. If a row is wrong, drop it or have the maker make it again. Only TRELLIS / gen3d rows stay `comparison_only`.
2. **Opus only picks.** Its 1 to 5 score may choose and filter items. Its words (`problems`, `looks_like`) are never copied into any file built here, and its score is never a pair label or a reward.
3. **Held-out nouns never reach training.** The 60 nouns in `HELD_OUT_SIBLINGS` (`worlds/gen/item_prompts.py`), and their near names, are scanned in the prompt, the item `name`, every `part` label, the Parts line and any thinking text. Any hit excludes the row.
4. **Every row names its maker**: provider, exact model id, route.
5. **No secrets** in any file, command line or log. Keys live in `.env` (git-ignored) and in Modal secrets. Never print `.env`.
6. **Every change to the plan, model, data rules, eval or schedule gets a row in `competition/DECISIONS.md` in the same commit.** The lead signs and pushes commits. Agents stage and hand over the command.
7. **Nothing trains on the Mac.** GPU work runs on Modal. Light Python (building files, calling APIs) runs locally through `uv`.
8. **Do not edit `worlds/gen/item_prompts.py`.** Its noun list also feeds the eval, so a change there changes the judges' prompts.

## Paths

| Name | Path |
|---|---|
| `REPO` = `HP` (Halo repo, branch `work`) | your clone of the private copy, e.g. `export REPO=$(git rev-parse --show-toplevel)` |
| `ITEMS_DATA` | the item data folder (not in git). Default: `runs/` beside the repo; set `export ITEMS_DATA=<folder>` otherwise. The scripts read the same variable |
| `TDP` (this plan's data) | `$ITEMS_DATA/training-data-plan` (the plan text itself is `competition/training-plan/`) |
| Data built by this plan | `TDP/data/` |
| New prompts and items | `$ITEMS_DATA/gen-rebuild/` |
| Eval results (local copy) | `$ITEMS_DATA/evals/<name>/` |
| Modal jobs | `pipeline/modal_jobs/` |
| Modal volume | `halo-runs`, mounted at `/mnt/halo` in every job |
| On the volume | `/mnt/halo/data/item-v1/` (datasets), `/mnt/halo/configs/` (YAML), `/mnt/halo/checkpoints/` (runs), `/mnt/halo/evals/` (eval outputs) |

## How commands are run

- **Local Python** (from `HP`), the pattern every existing script uses:
  `cd "$REPO" && uv run -q --no-project --python 3.12 --with numpy python <script> <args>`
- **Modal job**: `cd "$REPO" && modal run pipeline/modal_jobs/<file>.py --<arg> <value>`. Python argument names become flags with dashes (`gen_seed` is `--gen-seed`, as in the docstring of `pipeline/modal_jobs/eval_items.py`). `modal run --detach` keeps the job alive if the terminal closes. [V: https://modal.com/docs/reference/cli/run]
- **Copy to the volume**: `modal volume put halo-runs <local path> <remote path>` (add `--force` to overwrite). **Copy back**: `modal volume get halo-runs <remote path> <local folder>`. **List**: `modal volume ls halo-runs <path>`. [V: https://modal.com/docs/reference/cli/volume]
- **Images**: training uses `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one `H200`. The eval's server uses `public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133` on one `H100` (`pipeline/modal_jobs/serve_inkling_mini.py`); `run.hardware` in the manifest is `H100`. The eval script itself is a pure-Python client and grader, run from the repo root with `uv`. The Modal jobs run the Halo 1.3.0 inside the image, not our checkout (`human-docs/modal.md`).
- **A Modal function stops at its `timeout`.** The default is 300 seconds and the most is 24 hours. [V: https://modal.com/docs/guide/timeouts] Every GPU job sets one on purpose.
- **Prices used here**: H200 $4.99 an hour, H100 $4.29 (the project's Dec 4 notes, `CREDITS.md`).

## Tags used in this runbook

- **[V]** verified: I read the source page this session (URL given, or listed in `sources.md`).
- **[L]** local: read in this repo (path given).
- **[M]** measured today on local files.
- **[U]** unverified or an estimate. Replace it with a measurement before relying on it.

## Money: $150 for everything left, and a gate after every stage

- The budget is **$150 in all**: the Modal credit that is left ($230 credit, $64 used this month). The accepted caps: Stage 0 $15, Stage 1 $5, Stage 2 $45, Stage 3 $25, Stage 4 $30, reserve $30 (`PLAN.md` section 6).
- Spare, outside the $150: HuggingFace Jobs credits (150; `h200` $5.00 an hour; a job stops after 30 minutes unless `--timeout` is set [V: https://huggingface.co/docs/huggingface_hub/guides/jobs]) and Rupam's own credits. The plan no longer needs them: the official eval runs on a vLLM server and the base takes about 15 to 20 minutes a seed. White Circle's $500 is policy-check API calls ($0.0025 each), not GPUs: it is not on the critical path (step 10).
- **At the start** (task 0.3) and **after each stage**, write one block into `TDP/data/spend.md`: the time, today's Modal total, the total since the plan started, the stage's own spend, and the cap.
- Today's Modal total (the command `pipeline/ops/modal_cost_alerts.py` uses; billing lags up to about 30 minutes, so wait 30 minutes after the last job or say the number is early):
  `modal billing report --for today --json | python3 -c "import json,sys;R=json.load(sys.stdin);print(round(sum(float(r['cost']) for r in R),2))"`
- A stage spans midnight sometimes: add the days. The watcher's log has every 5-minute reading: `tail -3 $ITEMS_DATA/modal-cost.log`. Start it if it is not running: `cd "$REPO" && nohup python3 -m pipeline.ops.modal_cost_alerts > /dev/null 2>&1 &`. Each teammate watches their own Modal workspace.
- API spend (Mistral, Meta): read the provider's console; the Mistral ledger of `run_maker.py` is `$ITEMS_DATA/csv-rebuild/state/api_spend.jsonl`.
- **Then send the lead one message: what the stage found, what it cost against its cap, what the next stage will cost, and wait for "go".** No GPU job of the next stage starts before that.
- Inside a stage: if its spend reaches its cap, stop and ask, even mid-task.
- Always stop servers when a batch of work ends (`modal app stop halo-inkling-mini`). An idle server scales to zero after 5 minutes, a forgotten busy one does not.

## Stop and ask the lead when

- a stage's cap would be passed, a single job would cost more than $10 that this runbook has not listed, or any Mistral, Meta or Nebius API credit over $5 would be spent;
- a "done" check fails twice after the listed fix;
- a held-out hit appears in a file that is about to train;
- anything would be pushed, published, uploaded to HuggingFace, or committed;
- a decision in `PLAN.md` section 4 ("Rules with numbers") would have to bend.

## Step 00 tasks

| # | Task | Command | Done check | Owner, time |
|---|---|---|---|---|
| 0.1 | Halo setup check (AGENTS.md "Before any work") | `cd "$REPO" && git remote get-url origin && git remote get-url halo && grep -Eq '^base_commit: "[0-9a-f]{40}"$' competition/submission.yaml && echo OK` | prints two URLs and `OK` | Agent, 2 min |
| 0.2 | Modal is logged in and the volume is there | `modal volume ls halo-runs` | lists `hf`, `checkpoints`, `evals` | Agent, 1 min |
| 0.3 | Starting point for spend | Run the billing command above and write the first block of `TDP/data/spend.md` (today's total so far is the zero point; $58.35 was the last reading at 20:21 on Dec 7 [M]) | the file exists with one block | Agent, 2 min |
| 0.4 | Folders | `mkdir -p $ITEMS_DATA/training-data-plan/data $ITEMS_DATA/gen-rebuild` | both exist | Agent |
| 0.5 | Draft the DECISIONS rows of `PLAN.md` section 10 into `competition/DECISIONS.md`, staged with the change they record | edit that file | rows present | Agent, lead edits and commits |

If 0.1 fails: stop, show the lead the output, follow `AGENTS.md`. If 0.2 fails with an auth error: the lead runs `modal setup` in their own terminal.

Links: `AGENTS.md`, `human-docs/modal.md`, `competition/SETUP.md`.
