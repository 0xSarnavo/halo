# Step 01 (Stage 0): the official eval path, the budget test, the 2-hour plan

**Goal.** (a) Make the official eval "`run_item_eval.py` against a vLLM server". (b) Decide `--max_new_tokens` (12,000 or 15,000) from a real run of the untrained Mini on the eval's own prompts. (c) Check that base and ours on 3 seeds fit the judges' 2 hours.
**Scripts needed:** E2 (the engine switch in `run_item_eval.py`), E3 (LoRA flags in the serve script). Both in `scripts-to-write.md`.

## 0. The rule this step follows (corrected Dec 7, late)

`SUBMIT-CHECKLIST.md` ("Rerun environment"), the lead's notes from the organizers:
> The eval gets 2 hours on vLLM. Everything except training and the eval must fit in 30 minutes. They prefer the eval to call a vLLM server (`VLLM_SERVER_URL`) and include the launch command. Stay on the 1.3.0 vLLM image. They run `eval_command` as written, changing only the model and the seed, so document the arguments. The eval GPU is the one in `run.hardware`, otherwise B200 or B300.

So:
- **Official path:** `python -m worlds.eval.run_item_eval --engine vllm ...` with `VLLM_SERVER_URL` pointing at a vLLM server. Generation goes through the server. Grading stays pure Python.
- **Transformers is a fallback only** (`--engine transformers`), for a machine with no server.
- **One path for everything.** The arm and stage comparisons on seed 0 and the final table use the same engine. There is no separate "quick path" any more: `quick_eval.py` is only a thin wrapper around the official script (seed guard, looks log).
- **`run.hardware`: H100.** Every official number is made on one H100 with the launch command below.
- This changes the eval, so it needs a DECISIONS row (PLAN.md section 10, row 2).

## 1. The server (launch command)

Image: `public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133` (Halo's Inkling 2 vLLM image). One H100. This is the command `pipeline/modal_jobs/serve_inkling_mini.py` builds today [L], plus the LoRA flags for our adapter:
```bash
vllm serve thinkingmachines/Inkling-2-Mini \
  --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 \
  --served-model-name thinkingmachines/Inkling-2-Mini \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 1 \
  --max-model-len 49152 \
  --gpu-memory-utilization 0.82 \
  --reasoning-parser inkling \
  --enable-prefix-caching \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
  --enable-lora --max-lora-rank 16 --lora-target-modules qkvr wo_ud \
  --lora-modules item=<folder of the exported adapter>
```
- The last two lines serve our adapter beside the release: Halo's page says a saved adapter must first be written in the engine's layout with `halo run export-engine-adapter --adapter_dir <run>/checkpoint-N --output_dir <folder>`, that the server needs `--enable-lora` and a `--max-lora-rank` at least the adapter's, and that attention adapters need `--lora-target-modules qkvr wo_ud` (`agent-docs/models/inkling2.md`, "Serving a saved adapter"). A request then names `item` as its model. vLLM's own docs give the same flags [V: https://docs.vllm.ai/en/latest/features/lora.html].
- Halo wrote that section from a run on Inkling-2-Small. Its Mini section says no engine run has served Mini's adapters yet. **Step 02, T7 tests it. The whole official path for our model hangs on that test.**
- For the base alone, drop the last two lines.
- On our side the server is the Modal app `halo-inkling-mini` (`modal deploy pipeline/modal_jobs/serve_inkling_mini.py`), URL and key in `.env` as `MODAL_INKLING_URL` and `MODAL_INKLING_KEY`.

**The image question (the lead is asking the organizers).**
- "Stay on the 1.3.0 vLLM image": for Inkling 2 the 1.3.0 tag is `vllm-0.1.dev25249`. The docstring of `pipeline/modal_jobs/serve_inkling_mini.py` says it is built for Blackwell only and predates vLLM's support for Mini, so it cannot serve Mini on an H100 or H200. Halo's competition branch moved Inkling 2 to `vllm-0.34.0rc1.dev1133` (README, Dec 6, per the lead).
- **We plan for 0.34 on an H100.**
- **If the organizers say no:** try the 1.3.0 image on a B200 or B300 (one test, to see whether it serves Mini at all). If it cannot, the fallback is `--engine transformers`, with the true minutes stated in the manifest: the trained model is fast that way (short answers), the base is not (about 7.5 to 10.5 hours a seed by my estimate [U]).

## 2. The prior for the budget (what we already hold)

Share of valid answers of the untrained Mini whose output (thinking included) fits a budget [M]:

| Data | 3k | 8k | 12k | 15k | Gap 15k minus 12k |
|---|---|---|---|---|---|
| `$ITEMS_DATA/item-probe/inkling-mini` (299 valid of 300, OpenRouter) | 8.7% | 60.9% | 83.9% | 94.0% | 10.1 |
| Same, the 112 generator-style object prompts only | 11.6% | 70.5% | 89.3% | 95.5% | 6.2 |
| `$ITEMS_DATA/csv-mini2/one-shot-1` and `-2` (4,000 valid, Modal vLLM, 16k cap) | 5.4% | 60.4% | 88.2% | 97.4% | 9.2 |
| Same, counting every try, failed ones too (5,297 tries): valid and fits | 4.1% | 45.6% | 66.6% | 73.5% | 6.9 |
| `$ITEMS_DATA/evals/inkling2-mini-base-items-n16` (transformers, 16 prompts, 8k cap) | | 50% valid, 6,346 tokens mean, 4 of 16 at the cap | | | |

- The prior says 15,000 gives the base about 6 to 10 more points than 12,000. **It leans to 15,000.**
- Caveat: those answers used the teacher prompt (3 examples, "write a Parts line first") on CSV and probe prompts. The eval shows 1 example and short generator prompts on held-out nouns.
- The trained model should answer in about 1 to 2k tokens. So the budget barely moves our score. It sets the base's score and the eval's run time. A smaller budget would flatter our gain, so in doubt we take the larger one.

## 3. The budget rule (numbers fixed before the run)

Run the base once at 15,000 and once at 12,000 on the same 300 held-out prompts (`--gen_seed 1 --seed 1`), temperature 0.7.

- Compare **paired by prompt**: valid rate and composite at 15k minus at 12k.
- **Same** means: valid-rate gap under **3.0 points** (fewer than 9 of 300 prompts) **and** composite gap under **0.03**. Then pick **12,000**.
- Otherwise pick **15,000**.
- The final report is 3 seeds (1, 2, 3) at the chosen budget. The base's seed 1 run at the chosen budget **is** its official seed 1. Seeds 2 and 3 of the base are run once in Stage 4 and reused.
- **Why 3 points.** One run of 300 prompts pins a valid rate near 70% only to about 5 points either way (95%: 1.96 x sqrt(0.7 x 0.3 / 300) = 5.2). A gap under 3 is one the judges' rerun could not see, so the cheaper budget is as good. The two runs share prompts and seeds, so the gap itself is measured far more tightly: it is the prompts that only finish with the extra 3,000 tokens. The composite is 0 for an invalid item and at most about 0.95 for a valid one, so 0.03 is the same bar on that scale.
- **What would overturn the prior:** fewer than 9 of the 300 eval prompts being rescued by the extra 3,000 tokens.

## 4. The 2-hour plan (base and ours, 3 seeds each)

| Part | Time [U unless marked] |
|---|---|
| Server start, release loaded, adapter loaded | about 10 minutes |
| Base, one seed of 300 prompts at a 15k to 16k cap | 15 to 20 minutes (about 21 answers a minute on one H100 at a 16k cap [M, the lead's figure from today's runs]) |
| Base, three seeds | 45 to 60 minutes |
| Ours, three seeds (answers of 1 to 2k tokens) | about 15 minutes in all |
| **Total** | **about 70 to 85 minutes of the 120** |

- One server holds both models (the release and the adapter named `item`), so there is one start.
- "Everything except training and the eval must fit in 30 minutes": the server start and the adapter download are inside that.
- Task 1.2 records the real minutes per seed. If base plus ours would pass about 100 minutes, tell the lead: the choices are 12,000 as the budget (only if the rule of section 3 allows it) or fewer open requests tuned for speed. Never a budget picked for speed alone.

## 5. Things that still need care

1. **Reasoning effort.** Mini's chat template reads `reasoning_effort` (`none` 0.0, `minimal` 0.1, `low` 0.2, `medium` 0.7, `high` 0.9, `xhigh` and `max` 0.99) and writes "Thinking effort level: <number>" as a system line. With none given it uses 0.9. [V: the hub file `chat_template.jinja`, re-checked in step 02, T3] The eval sends none, so both models run at the model's shipped default. **Default: leave it.** If a level is ever set it must be set for both models, the training rows must be rendered at the same level (`reasoning_effort_field`, `agent-docs/reference/configuration-reference.md#commonscriptarguments`), and it needs a DECISIONS row.
2. **Seeds on a server.** The script sends a per-request `seed` built from `--seed` and the prompt's index. A rerun with the same seed should give the same answers on the same server build [U: check once by running 20 prompts twice]. Speculative decoding and request batching can still change a draw, so "same result" means statistically, not token for token. The launch command is part of the eval for that reason.
3. **Same seed, two budgets.** With the same `seed`, the first 12,000 tokens should be the same draw in both runs. Then the 15k run already holds the 12k answer. Task 1.2 prints that view as a cross-check.
4. **Tokens per item** are the server's `completion_tokens` (thinking included), the same thing the transformers engine counts.
5. **The trained model must run on the same server path.** If T7 fails (the adapter cannot be served), step 02 lists what is left, and the lead is told at the gate.

## 6. Tasks

### 1.1 Build E2 and E3, start the server (agent, about 2 hours of coding, then 10 minutes, about $0.50)
- E2: `--engine vllm` in `run_item_eval.py`. E3: LoRA flags in the serve script. Specs and tests in `scripts-to-write.md`.
```bash
cd "$REPO"
modal deploy pipeline/modal_jobs/serve_inkling_mini.py
set -a; . ./.env; set +a
export VLLM_SERVER_URL="$MODAL_INKLING_URL" VLLM_API_KEY="$MODAL_INKLING_KEY"
curl -s -o /dev/null -w "%{http_code}\n" "$VLLM_SERVER_URL/health"
```
- Done check: the last line prints `200` after the cold start. (Loading `.env` this way prints nothing.)
- The server scales to zero after 5 idle minutes. Stop it when a batch of work ends: `modal app stop halo-inkling-mini`.

### 1.2 The two budget runs, official script (agent, 15 to 20 minutes each [U], about $1.50 each)
In the shell of task 1.1:
```bash
PY="uv run -q --no-project --python 3.12 --with numpy python"
$PY -m worlds.eval.run_item_eval --engine vllm --model thinkingmachines/Inkling-2-Mini --n 300 --split held_out \
  --gen_seed 1 --seed 1 --max_new_tokens 15000 --temperature 0.7 --concurrency 48 --visual none \
  --out $ITEMS_DATA/evals/base-15k-g1-s1
$PY -m worlds.eval.run_item_eval --engine vllm --model thinkingmachines/Inkling-2-Mini --n 300 --split held_out \
  --gen_seed 1 --seed 1 --max_new_tokens 12000 --temperature 0.7 --concurrency 48 --visual none \
  --out $ITEMS_DATA/evals/base-12k-g1-s1
```
- Done check: both folders hold `items.jsonl` (300 lines) and `summary.json` (with `engine`, `seconds`, `max_new_tokens`, `cap_hit_share`).
- Decide:
```bash
cd "$REPO" && python3 - <<'EOF'
import json
def load(name):
    return ({r['id']:r for r in (json.loads(l) for l in open(f'$ITEMS_DATA/evals/{name}/items.jsonl'))},
            json.load(open(f'$ITEMS_DATA/evals/{name}/summary.json')))
def comp(r): g=r['grade']; c=g.get('composite'); return c if c is not None else (g.get('composite_structure') or 0.0)
(A,sa),(B,sb)=load('base-15k-g1-s1'),load('base-12k-g1-s1'); n=len(A)
for name,R,s,cap in (('15k',A,sa,15000),('12k',B,sb,12000)):
    print(name,'valid %.1f%%'%(100*sum(r['grade']['gate'] for r in R.values())/n),
          'composite %.3f'%(sum(comp(r) for r in R.values())/n),
          'tokens/item %.0f'%(sum(r['output_tokens'] for r in R.values())/n),
          'at cap %.1f%%'%(100*sum(r['output_tokens']>=cap for r in R.values())/n),
          'minutes %.1f'%(s['seconds']/60))
only15=sum(A[i]['grade']['gate'] and not B[i]['grade']['gate'] for i in A)
only12=sum(B[i]['grade']['gate'] and not A[i]['grade']['gate'] for i in A)
gap_valid=100*(only15-only12)/n; gap_comp=sum(comp(A[i])-comp(B[i]) for i in A)/n
print('paired: valid only at 15k',only15,'only at 12k',only12,'gap %.1f points'%gap_valid,'composite gap %.3f'%gap_comp)
print('12k view cut from the 15k run: valid %.1f%%'%(100*sum(A[i]['grade']['gate'] and A[i]['output_tokens']<=12000 for i in A)/n))
print('DECISION:', '12000' if (gap_valid<3.0 and gap_comp<0.03) else '15000')
EOF
```
- Done check: the last line reads `DECISION: 12000` or `DECISION: 15000`. Write it with the table and both wall times into `TDP/data/eval-budget.md`. Copy the chosen run's folder to `$ITEMS_DATA/evals/final-base-g1-s1`. Draft the DECISIONS row (PLAN.md section 10, row 1).
- If "only at 12k" is more than 5 prompts, the two runs did not share their draws (section 5, point 3). The rule still holds; say so in the note.
- Then the base on seed 0 at the chosen budget (every arm and stage is compared with it): the same command with `--gen_seed 0 --seed 0 --max_new_tokens <BUDGET> --out $ITEMS_DATA/evals/quick-base-g0`. About $1.50.

### 1.3 Fill the 2-hour table with real minutes
From `summary.json`: minutes per base seed at the chosen budget. Write the table of section 4 with the measured number into `TDP/data/eval-budget.md`. Ours is filled in after step 02, T7 and again in Stage 2.

### 1.4 Stage 0 gate (with step 02's tests)
One message to the lead: the budget decision with its table; minutes per base seed and the 2-hour total; whether our adapter can be served on the official path (T7); which trainers run; spend so far against the $15 cap. **Wait for "go".**

## 7. If it fails

| Problem | Fix |
|---|---|
| The endpoint answers 401 | The key is not loaded. Load `.env` as in task 1.1 |
| Many requests time out | Lower `--concurrency` to 32. One H100 took 48 open calls with nothing waiting [L: `pipeline/modal_jobs/serve_inkling_mini.py`] |
| Replies are empty at the cap | Expected for answers that never finish. They count as failed |
| A base seed takes over 30 minutes | Check the server did not scale to a cold start mid-run; check `--concurrency`; report the number at the gate |

## 8. Owner, time, cost

| Task | Owner | Time | Cost [U] |
|---|---|---|---|
| 1.1 | Agent (Opus builds, Fable reviews) | 2 to 3 h | $0.50 |
| 1.2 | Agent | 1 h | about $5 (three runs and server starts) |
| 1.3, 1.4 | Agent reports, **lead: go** | 15 min | 0 |

Links: `worlds/eval/run_item_eval.py`, `worlds/eval/generate.py`, `worlds/gen/teach.py` (the request code to share), `pipeline/modal_jobs/serve_inkling_mini.py`, `agent-docs/models/inkling2.md` ("Serving a saved adapter"), `SUBMIT-CHECKLIST.md` ("Rerun environment").
