# Training data plan: the runbook

> **Decided Dec 8 (lead): train single items only until Dec 10; a scene composer (planner writes objects with size and place, Mini makes each item, code scales and places them) comes after, as a demo if Dec 11-13 allows. The grid stays chosen automatically from the object's size class (small 16, medium 24, large 32) and hidden from the user; Mini is not asked to pick it (keeps data, eval and checker unchanged; fewer scale errors).**

Dec 7, 2026 (evening, IST). Cutoff: Dec 10, 11:59 PM CET = **Dec 11, 4:29 AM IST**. Times here are IST (CET + 4:30).

> **Organizers' answers (Dec 8): (1) the eval's vLLM server may use `halo:vllm-0.34.0rc1.dev1133` for Inkling-2-Mini; (2) the eval's 2 hours are PER SEED (one seed = base + ours on that seed), so 300 prompts at 15k fits easily and n=500 is affordable; (3) `TML-d24-varloop-research` (Apache-2.0 variable-pass sibling of Inkling 2 Mini) also counts as an ft-inkling base.**

> **Note (Dec 7, late):** the official cutoff moved to **Dec 13, 11:59 PM PT** (Dec 14, 1:29 PM IST; Halo's competition README, Dec 6). The lead keeps this plan's Dec 10 schedule as the working target; Dec 11–13 is spare time (breaks, reruns, the reserve stages such as GRPO or n=500 evals). Also settled upstream: Inkling 2 is served from `halo:vllm-0.34.0rc1.dev1133`, and saved Inkling adapters serve on vLLM (agent-docs/models/inkling2.md, "Serving a saved adapter"), which makes the Stage 0 serving test likely to pass.
It follows the lead's answers of Dec 7. Writing it changed no data and no code.
Tags: **[V]** I read the source this session, **[L]** a file in this checkout, **[M]** measured today, **[U]** unverified or an estimate. Full list in `sources.md`.

## Decided Dec 7 (by the lead)

1. **Money:** $150 in all, the Modal credit left ($230 credit, $64 used this month). Caps: Stage 0 $15, Stage 1 $5, Stage 2 $45, Stage 3 $25, Stage 4 $30, reserve $30. A spend report and the lead's go after every stage.
2. **"crown":** the held-out scan stays strict. All 187 hit rows are dropped.
3. **No validation nouns.** All 240 train nouns go into training. Every decision (thinking arm, checkpoint, SFT against DPO and SMPO) is measured on generator seed 0. Seeds 1 to 3 stay untouched for the report.
4. **The official eval runs through a vLLM server** (corrected late Dec 7 from the organizers' rule in `SUBMIT-CHECKLIST.md`): `run_item_eval.py --engine vllm` with `VLLM_SERVER_URL`, the launch command documented, image `halo:vllm-0.34.0rc1.dev1133`, `run.hardware` H100. Transformers is a fallback only. The base takes about 15 to 20 minutes a seed that way, so the earlier "$110 to $160 base eval" problem is gone. HuggingFace and Rupam's credits stay as spare.
5. **White Circle's $500** is policy-check API calls, not GPUs. It stays off the critical path.
6. **Evals:** 300 prompts x 3 seeds, base and ours inside the judges' 2 hours. One engine for every number. The eval budget (12k or 15k) is set by test.
8. **Open with the organizers (the lead is asking):** which vLLM image the rerun may use for Mini. "The 1.3.0 vLLM image" for Inkling 2 is `vllm-0.1.dev25249` (Blackwell only, older than Mini support). We plan for 0.34.
7. **Methods:** SFT first and pushed as far as it goes; DPO and SMPO kept only if one beats extra SFT of the same GPU time; GRPO only with spare time.

## 0. Rules (they bind every step)

1. **Every row names its maker, Claude models included** (lead's decision Dec 8, `competition/DECISIONS.md`): `teacher_provider`/`teacher_model` name the exact model, and the dataset card plus `finetune.generated_with` list them (Terms §4.2 attribution). Agents write code, filters, this plan and the writeup — never row content. Prompts come from our generator code or a named model. A wrong row is dropped or made again by a maker. Only TRELLIS / gen3d rows stay `comparison_only`.
2. **Opus only picks.** Its 1 to 5 score chooses and filters. Its words are stripped. Its score is never a pair label or a reward.
3. **Held-out nouns never reach training.** The 60 nouns and their near names are scanned in the prompt, item name, part labels, Parts line and thinking. A hit excludes the row.
4. **Every row names its maker** (provider, exact model id, route).
5. **No secrets** in files, commands or logs.
6. **A row in `competition/DECISIONS.md` for every change** to plan, model, data rules, eval or schedule, in the same commit. The lead signs and pushes.
7. **$150 for everything left.** After each stage: report the spend, wait for the lead's go.
8. Nothing trains on the Mac. The eval's noun file (`worlds/gen/item_prompts.py`) is never edited.

## 1. Contents

| File | Stage | What |
|---|---|---|
| `PLAN.md` | | This overview: stages, money, rules with numbers, schedule, risks |
| `steps/00-setup.md` | | Paths, how commands run, tags, the spend report, when to stop and ask |
| `steps/01-eval-budget.md` | 0 | The official eval path (vLLM server, launch command), 12k against 15k, the 2-hour plan |
| `steps/02-quick-tests.md` | 0 | Template render, SFT smoke, merge, SMPO and DPO smokes, serving a trained adapter, probe judging |
| `steps/03-master-table.md` | 1 | One table of every item we hold |
| `steps/04-new-prompts-items.md` | 1 | About 1,900 generator prompts and about 900 CSV-noun prompts, makers, blind picks |
| `steps/05-select-clean-split.md` | 1 | Selection rules, strict held-out scan, caps, seeds, what deciding on seed 0 costs, contamination table |
| `steps/06-training-files.md` | 1 | The exact Halo files, one example row each, negatives, replay rows |
| `steps/07-sft.md` | 2 | Two thinking arms, the full SFT run, full YAML, checkpoint choice |
| `steps/08-preference.md` | 3 | DPO and SMPO from the SFT adapter, the equal-compute SFT arm, full YAML |
| `steps/09-final-eval-release.md` | 4 | Freeze, one adapter over the release, the official table on three seeds, the timed rerun, cards, hand-over |
| `steps/10-grpo-if-time.md` | reserve | Offline GRPO, only with spare time and money |
| `scripts-to-write.md` | | 15 scripts and 3 edits (the eval's engine switch first), each specified to be built from its description |
| `sources.md` | | Every source, what was confirmed, what is unverified |

Each step file gives: goal, inputs, outputs, exact commands, a "done" check, what to do when it fails, when to ask the lead, owner, time, cost, links.

## 2. What the lead decided, and what follows

| Decision | Effect on the plan |
|---|---|
| $150 in all with accepted caps, a gate after every stage | Section 6, and the gate at the end of each stage's step file |
| The official eval calls a vLLM server; transformers is a fallback | E2: `run_item_eval.py --engine vllm`. Step 01 has the launch command. `quick_eval.py` (S14) is only a wrapper with a seed guard |
| Eval budget by test: 12k and 15k, same 300 prompts, seed 1 | Step 01, on the endpoint, with a fixed threshold |
| 300 prompts x 3 seeds, the base run once and reused | Step 09 |
| SFT first, pushed as far as it goes | Stage 2: two thinking arms x 2 epochs, the winner's style on the full set, plus 1 epoch |
| Then DPO and SMPO from the SFT adapter, kept only if one beats more SFT at equal compute | Stage 3 |
| GRPO only with spare time | Step 10, paid from the reserve |
| Generator prompts on the 240 train nouns, plus CSV nouns as short prompts | Step 04 |
| No validation nouns; decide on seed 0 | Step 05, section 3: the cost in rigour and seven rules that limit it |
| Base and ours, 3 seeds each, inside 2 hours on one H100 | Step 01, section 4 (about 70 to 85 minutes planned); step 09, task 9.3b times it |
| A runbook a smaller model can follow; sources read first-hand | The step files, `scripts-to-write.md`, `sources.md` (41 pages read this session) |

## 3. The path on one page

1. **Stage 0, tonight and early Dec 8:** the eval's engine switch, the budget test through the official script, the quick tests, and the test that our adapter can be served. Makers start on generator prompts in parallel (no cash).
2. **Stage 1, through Dec 8:** master table, new prompts and items, blind picks, selection, files. Data freeze at 20:00.
3. **Stage 2, Dec 8 midday to Dec 9 morning:** two thinking arms on matched sets, pick the style by 16:00, then the full run overnight with a quick score at each epoch.
4. **Stage 3, Dec 9 morning:** merge the SFT adapter, DPO, SMPO, extra SFT of the same GPU time, keep or drop by 13:00.
5. **The base's official seeds:** seed 1 comes from the budget test. Seeds 2 and 3 take about 20 minutes each, once, any time after the Stage 0 gate.
6. **Stage 4, Dec 9 evening:** model freeze at 19:00, the frozen model on seeds 1 to 3, the official table.
7. **Dec 10:** cards, decision rows, writeup, publishing by the lead.

**What ships if a stage fails:** always the last model that won its rule. In order: the winning thinking arm (Dec 8, 16:00), the full SFT run's chosen checkpoint, that plus a kept preference adapter.

## 4. Rules with numbers (fixed before the runs)

| Rule | Number | Where |
|---|---|---|
| Eval budget | Base at 15k and 12k, same 300 prompts, generator seed 1, same per-prompt seed. "Same" = valid-rate gap under 3.0 points **and** composite gap under 0.03, paired by prompt: then 12,000. Otherwise 15,000 | `steps/01` |
| Why 3 points | A 300-prompt run pins a 70% valid rate only to about 5 points either way, so the judges' rerun could not see a gap under 3. In doubt the base gets the larger budget | `steps/01` |
| Prior | Saved Mini outputs say 15k gives 6 to 10 points more than 12k [M]. Expect 15,000. Overturned only if fewer than 9 of 300 eval prompts need the extra tokens | `steps/01` |
| One eval path | `run_item_eval.py --engine vllm` against the documented server on one H100, for every comparison and for the final table. Transformers only as a fallback, never mixed into a comparison | `steps/01` |
| Seeds | Every decision: seed 0. Report: seeds 1, 2, 3, which no trained model touches before the freeze. Training prompts: seeds 1000 and up, `train` split | `steps/05` |
| "Beats" | Composite difference on the tuning seed, paired by prompt, 95% bootstrap interval above 0, and tokens per item not up by more than 20% | `steps/07`, `steps/08` |
| Thinking arm | Arm M (Mini's own thinking) wins only if it beats arm P (the maker's Parts line). Otherwise P | `steps/07` |
| Third epoch | Replaces epoch 2 only if it beats it on seed 0 | `steps/07` |
| Preference stage | Kept only if it beats the better of the SFT model and the SFT model plus equal-compute extra SFT, and the lead's 20-item look is clean | `steps/08` |
| Row selection | Checker valid, judge score 4 or 5, no held-out hit in any sense of the word, no copy of an example item, answer up to 2,500 tokens, row up to 6,500 | `steps/05` |
| Caps | 2 items per prompt (3 for bare generator prompts), 15 rows per noun, one maker at 60% or less, long CSV prompts at 33% or less, replay about 6% [U] | `steps/05`, `steps/06` |
| Validation | None. All 240 train nouns train. Halo's required `test` split is a placeholder copy of train rows and decides nothing | `steps/05`, `steps/06` |
| Freezes | Data: Dec 8, 20:00. Model: Dec 9, 19:00 | section 7 |

## 5. Eval size: 300 prompts x 3 seeds, and why it is enough

- **One seed, 300 prompts:** a valid rate near 70% is known to about 5 points either way (95%: 1.96 x sqrt(0.7 x 0.3 / 300) = 5.2). Near 95% it is about 2.5 points.
- **Three seeds pooled, 900 prompts:** about 3 points at 70%, about 1.4 at 95%.
- **Why that is enough:** the gap we expect between base and trained is 20 points or more. The base was 50% valid on its one 16-prompt run and about 74% in saved tries at 15k [M]; the target is 95%. Base and trained answer the same prompts, so the difference is taken prompt by prompt, which is tighter still.
- **What it cannot show:** a 2 to 3 point gain between two trained models. So a stage is kept only when its interval is above 0, and small gains are not claimed.
- **500 prompts a seed** (if the reserve is untouched) would tighten one seed to about 4 points. It would not change the conclusion, so it is last in line.

## 6. Money: $150, stage caps, gates

How I priced things (my measured inputs):
- The vLLM endpoint: about $0.003 an item at a 16k cap, and about 21 base answers a minute on one H100 (the lead's figures; today's Modal bill for about 6,800 Mini generations agrees with the price) [M]. So a 300-prompt base seed is about 15 to 20 minutes and about $1.50 with the server's start.
- Training: about 2,000 tokens a second on one H200 (the Dec 4 smoke test: 5 steps, about 100k tokens a step, about 50 s a step) [M, a single short run].
- H200 at $4.99 an hour, H100 at $4.29 (Modal, Dec 4 prices).

| Stage | Cap (accepted) | My estimate [U] | Where I am unsure |
|---|---|---|---|
| 0: tests | $15 | $12: three base runs through the official script $4.50, SFT smoke $1.50, merge and two smokes $3, serving test $3 | Server start costs |
| 1: data build | $5 | $5: Mistral API fallback $1 to $3, CSV nouns under $1, replay rows $2 | The third maker uses Meta partner credit, on the lead's word |
| 2: SFT | $45 | $38: arms $7.50, full run of 3 epochs $21, seven seed 0 scores with exports and server starts $9 | If our adapter cannot be served (step 02, T7), scores need the transformers fallback: about $15 more, and the lead decides first |
| 3: DPO, SMPO, extra SFT | $25 | $19 to $23: merge and check $3, three runs $11, three seed 0 scores $5 to $9 | The same serving question |
| 4: official final | $30 | $13: one adapter and its check $2, base seeds 2 and 3 $3, ours on three seeds $2, one timed full pass on a fresh server $6 | How long our model's longest answers run |
| Reserve | $30 | Reruns; then, on the lead's word: a general check ($10 to $20), extra SFT runs, step 10 (about $18), 500 prompts a seed | |
| **Total** | **$150** | about $90 planned | |

**Outside the $150.**
- Claude subscription: about 3,100 judging calls (230 probe, about 2,900 new prompts). Vibe: about 5,900 Mistral items.
- HuggingFace Jobs credits (150) and Rupam's credits: spare. Nothing in the plan needs them now.
- White Circle: $500 of policy checks at $0.0025 each. Not GPUs. Possible uses are in step 10, section 2b. Nothing depends on it.

**Gates.** After each stage the agent writes a block in `TDP/data/spend.md` (the command is in `steps/00-setup.md`), sends the lead one message (what was found, spend against the cap, the next stage's cost) and waits for "go". Inside a stage, reaching the cap means stop and ask.

## 7. Schedule and gates

| When (IST) | Work | Step | Owner | Gate |
|---|---|---|---|---|
| Dec 7, 22:00 to Dec 8, 02:00 | Setup. Write E2 (the engine switch), E3, S11, S1, S4. Budget runs through the official script. Blocklist. Generator prompts. Mistral through Vibe starts | 00, 01, 04 | Agent. **Lead approves the blocklist** | |
| Overnight | Write and test S2, S3, S7, S6, S10, S14, S15. T3, T4, T5, T7. Makers run | 02, 03 | Agent | |
| Dec 8, 09:00 | **Stage 0 gate:** budget fixed, minutes per seed against the 2 hours, trainers proven, our adapter served or not, spend | 01, 02 | Agent reports, **lead: go** | G-S0 |
| Dec 8, 09:00 to 12:00 | Master table, T6, CSV nouns (lead approves the list), noun prompts to makers, arm sets built | 03 to 06 | Agent, lead | |
| Dec 8, 12:00 to 16:00 | Train the two arms, quick scores, pick the style | 07 | Agent | **G2, 16:00: thinking style** |
| Dec 8, 14:00 to 20:00 | Replay rows. Judging of new items continues. Selection on what is judged | 04 to 06 | Agent | |
| Dec 8, 20:00 | **Data freeze = Stage 1 gate.** Lead reads 100 rows. Build the full set | 05, 06 | Agent, **lead signs off** | G-S1 |
| Dec 8, 21:00 to Dec 9, 03:00 | Full SFT run, 3 epochs, quick score of each epoch, chained | 07 | Agent | |
| Dec 9, 08:00 | **Stage 2 gate:** choose the checkpoint on seed 0, spend | 07 | Agent reports, **lead: go** | G-S2. If the full run is not scored by 12:00, Stage 3 is skipped |
| Dec 9, 08:30 to 13:00 | Merge. DPO, SMPO, extra SFT. Quick scores. The rule | 08 | Agent, lead looks at 20 items | **G-S3, 13:00: keep or drop** |
| Dec 9, 13:00 to 19:00 | Reserve work, only on the lead's word | 07 section 4, 10 | Agent | |
| Dec 9, 19:00 | **Model freeze.** Base seeds 2 and 3 (once). Only now: the frozen model on seeds 1 to 3. The table. One timed full pass on a fresh server | 09 | Lead decides, agent runs | G-S4 |
| Dec 10, 08:00 to 14:00 | Contamination table, cards, decision rows, clean-checkout run of the eval command against the server | 09 | Agent | |
| Dec 10, 14:00 to 22:30 | Writeup, commits, HuggingFace public, public fork pushed by 22:30 (18:00 CET) | 09 | **Lead** | The working target. Dec 11 to 13 is spare (see the note at the top) |

Cut order when late: step 10, Stage 3, the CSV-noun prompts, the third maker, the third epoch. Never cut: the full SFT run (or the winning arm if it is not ready), the three report seeds, the dataset card, the writeup.

## 8. Defaults taken (the lead can change any)

- Items per prompt: up to 2 scored 4 or more, different makers first.
- Makers: judge the probe set first, one maker at 60% or less, report the real share.
- Opus scores: pick and filter only.
- Mini's own data: failed tries as rejected answers; good own items as a small share (10% in P style, or 20% in M style if arm M wins); rebuilds wait until scored.
- Public datasets: only the scrape "allowed" list (MIT / Apache-2.0 / CC-BY, vetted in `runs/scrape/02-datasets/datasets.jsonl`), converted to `item.v1` by code with `source` + `license` on every row and credited in the card and `builds_on`; ext rows capped at 20% of train (lead's decision Dec 8). BlendNet instructions and the 208,966 scraped real prompts are prompt sources only, never rows as-is, and every prompt is blocklist-scanned first.
- Splits: no validation set; seed 0 for every decision; seeds 1 to 3 for the report; every text field scanned; any hit drops the row.
- Terrain: out of training for now.
- Replay: about 300 rows of the untrained Mini's own answers to UltraChat prompts.
- Reasoning effort: the template's default for both models.
- KTO: not used. A "no thinking" arm: not now (first in line for the reserve).
- Fresh samples from the trained model for training: only in step 10.
- Bar: valid rate 95% or more on held-out nouns, clearly fewer tokens per item than the base, composite up with the interval above 0.

## 9. Open points for the lead

1. **With the organizers (the lead is asking):** may the rerun use `halo:vllm-0.34.0rc1.dev1133` for Mini? The "1.3.0 vLLM image" for Inkling 2 is `vllm-0.1.dev25249`, Blackwell only and older than Mini support. If they say no: try that image on a B200 or B300, and if it cannot serve Mini, fall back to `--engine transformers` and state the minutes (step 01, section 1).
2. **If our adapter cannot be served on vLLM** (step 02, T7): merged weights, or the transformers fallback for our model only. The lead decides at the Stage 0 gate.
3. **Third maker** (Meta credit, about $30), once T6 is in.
4. **General check:** run ours from the reserve ($10 to $20), or state "not measured"?

## 10. Rows to add to `competition/DECISIONS.md`

Each row goes straight into `competition/DECISIONS.md`, staged in the same commit as its change. The lead edits, signs and pushes.
1. Eval budget chosen by test (12k against 15k, seed 1, the 3-point rule), with the numbers. Replaces the 3,000 default.
2. The official eval is `run_item_eval.py --engine vllm` against a documented vLLM server (image `halo:vllm-0.34.0rc1.dev1133`, one H100, `run.hardware` H100), transformers as a fallback. Report: 300 prompts x seeds 1, 2, 3, valid rate, structure composite and tokens per item. Seed 0 is the tuning seed. Replaces "generation runs with transformers in one process".
3. No validation nouns: all 240 train nouns train. Every decision is made on seed 0, with the limits of step 05, section 3. Replaces the validation-noun idea.
4. Thinking style chosen by two SFT arms. Replaces the Dec 5 thinking shape (made for worlds).
5. Method: SFT first; DPO and SMPO kept only if one beats equal-compute extra SFT; GRPO only with spare time. Replaces "SFT then offline GRPO".
6. New prompts: generator prompts on train nouns and short prompts on CSV nouns named by Mistral; makers; Opus pick only.
7. Held-out scan widened to item names, part labels, Parts lines and thinking, with a near-name list, and strict: a hit in any sense drops the row ("crown" as a tree part included).
8. Opus scores are for picking only, never labels or rewards.
9. Mini's failed tries as rejected answers; its good items as a small share.
10. Replay rows from Mini's own answers on UltraChat prompts.
11. Caps (2 per prompt, 15 per noun, one maker at 60%, long CSV at 33%); terrain out for now; allowed-list public datasets converted by code, `source`+`license` per row, ext rows at 20% of train max.
12. Items re-laid-out by code into one layout, values unchanged, voxels checked.
13. Budget: $150 with caps $15, $5, $45, $25, $30 and a $30 reserve, a gate after each stage.
14. The released model is one LoRA adapter in the engine's layout, served over the hub release (or merged weights if the adapter cannot be served).
The Dec 6 and 7 rows that waited in the lead's draft went into `competition/DECISIONS.md` with the handoff commit (Dec 7).

## 11. Risks

| Risk | What we do |
|---|---|
| The organizers refuse the 0.34 vLLM image | Asked now. Fallback: the 1.3.0 image on B200 or B300 if it serves Mini, else the transformers engine with the true minutes |
| Our adapter cannot be served on vLLM (Halo has no Mini run of it) | Step 02, T7 in Stage 0, two routes. Else merged weights, or transformers for our model only, on the lead's decision |
| Base plus ours pass the 2 hours | Planned at 70 to 85 minutes; measured in Stage 0 and timed end to end in Stage 4 |
| Halo 1.3.0 in the image differs from the docs in the checkout | Step 02 tests each thing we rely on |
| The merge between stages fails | No preference stage. SFT ships |
| New items land late, or the judge hits a limit | Freeze with what is judged. Today's data alone makes a full SFT set |
| Short thinking leaks into general prompts [V: 2605.21127] | Replay rows with Mini's own thinking; a general check from the reserve if the lead wants it |
| The preference stage hurts [V: 2410.08847, 2402.13228] | SFT anchor in both losses, watch `logps/chosen`, the keep rule |
| A held-out noun slips in | Every text field scanned, the build stops on a hit, the hit table is in the card |
| Every decision is made on seed 0, which shares its 60 nouns with the report | Seven rules (step 05, section 3): seed 0 only, a guard in `quick_eval.py`, rules fixed first, looks counted, no reading by noun, only clear wins kept, said in the writeup |
| No validation set, so no early overfitting signal | Epoch 2 is the default; epoch 3 must beat it on seed 0 |
| A row lacks provenance, or a judge word leaks into a row | Every row carries teacher/source columns (Claude makers included, named, Dec 8); builders refuse Claude critics and never read judge text; the lead reads 100 rows |
| A maker copies a teacher example (the 12 example items have no maker recorded) | Overlap check against the 12 examples; copies are dropped |
| One maker's style dominates (86% Mistral today [M]) | The cap, a third maker, the real share reported |
| A single judge | Scores only pick within a prompt [V: 2402.04788]; the lead's 100-row read |
| A server left running | Stop it after each batch of scores (`modal app stop`); the spend watcher logs every 5 minutes |

## 12. Who does what

| Who | Does |
|---|---|
| **Lead** | Says "go" at each stage gate. Asks the organizers about the vLLM image. Approves: the blocklist, the CSV noun list, any spend over a cap or from the reserve, the data freeze, the model freeze, what ships. Looks at 20 items after Stage 3. Reads 100 rows. Signs commits, types secrets, publishes |
| **Agents** | Opus builds the scripts, Fable reviews them. Any agent, a small one too, runs the step files in order and stops where they say "stop and ask". No agent writes row content |
| **Makers** | Mistral Large 4 (Vibe, API fallback), a third allowed maker; the untrained Mini for replay answers and its own tries; the probe set's Claude rows (opus/sonnet/haiku) train too, named (Dec 8) |
| **Judge** | Claude Opus, blind, scores only |
