# Next run: what we found and what to do (for Rupam and Rupam's agent)

Team file. Dec 13, 2026, 01:00 IST. Cutoff: **Dec 14, 13:29 IST** (Dec 13, 11:59 PM PT).

Read `AGENTS.md` first, then this file. It is about the Dec 9 report, "Blocks-only LoRA training report". Where it differs from the old schedule in `training-plan/PLAN.md`, follow this file. The rules in `DECISIONS.md` still apply.

**Status: proposed.** Items marked **[lead]** wait for Sarnavo's yes. Do not start them before that.

## 1. Please do first

1. **Push the Dec 9 training, adapter-conversion and serving code** to `work`. As of Dec 13, 00:42 IST, `origin` has no commits from that run. Unpushed work is not recorded, and the judges need the code. Our Dec 8 notes say a trained Mini could not be served on `halo:vllm-0.34.0rc1.dev1133`. Your report says it was, so the fix matters most. Add a short note on how it works.
2. **Share the eval outputs** for checkpoints 57 and 114: `items.jsonl` and `summary.json`, in the private HuggingFace org. We only have the PDF.
3. **Answer these in your note:**
   - Which `reasoning_effort` did training and eval use? If none was set, the chat template uses 0.9 (high).
   - Did the 316 rows have any `reasoning_content`?
   - What is `commands_mean` for checkpoint 114? Base is 19.1.
   - Why were the Mistral, Muse and other rows left out?

## 2. What we found

Dec 9 result, seed 0, 300 prompts:

| | Base | Checkpoint 114 |
|---|---|---|
| Valid | 233 | 243 |
| Failed at the 15,000-token cap | 14 | 41 |
| Failed for other reasons | 53 | 16 |
| Composite | 0.717 | 0.753 |
| Mean output tokens | 7,846 | 9,462 |

- **Training fixed most format mistakes, but more answers ran out of room.** The composite gain is +0.036, 95% interval [-0.023, +0.098], so it is not proven.
- **Base's main mistake is decimals.** 37 of its 67 failures are `bad_number`, nearly all decimals such as 7.5 in `line.from` or `line.to`, where whole numbers are required.
- **Most tokens are thinking.** About 81 to 84% in base outputs (estimate).
- **Why training made answers longer is not known.** The TRELLIS rows (up to 120 commands) and the thinking setting are the main suspects.
- **TRELLIS rows were used for training.** 117 of the 316. The Dec 8 row in `DECISIONS.md` keeps TRELLIS comparison-only, so checkpoint 114 cannot be submitted unless the lead changes that rule.
- **The composite does not measure looks.** It is mostly a validity score, and its correlation with blind judge scores is 0.03 to 0.10. Report the valid rate next to it, and add a blind vote on block pictures.
- **A retry is a strong baseline.** We estimate one retry would take base from 77.7% to about 95% valid. Say this openly in the writeup.

## 3. Fix the training data

The selector keeps 229 of 22,339 rows. We simulated the fixes on `master.jsonl`:

| Selection | Rows |
|---|---|
| As it is now | 229 |
| Judge-score join fixed | 341 |
| **Join fixed, plus CSV prompts of 6 words or fewer, no style cap on them** | **1,719** |
| Join fixed, no style cap at all | 3,648 |

Use the **1,719** set: 1,490 short CSV prompts and 229 generator rows. By maker: Mistral 678, Mini 470, Muse 315, Claude 127, others 129. Eval prompts are mostly 2 to 4 words, so short prompts match them best.

1. **Join bug, `worlds/data/build_master.py`.** `probe_judge.get((row["id"], candidate))` looks up the folder name, but the verdict files use short names, so every non-Claude probe row has no score. Map them:

   | Verdict key | Folder |
   |---|---|
   | `luna` | `codex-luna` |
   | `glm` | `glm-5.4` |
   | `sol` | `codex` |
   | `muse` | `meta` |
   | `qwenmax` | `qwen4-max` |
   | `small` | `inkling-small` |
   | `deepseek` | `deepseek-v4-pro` |
   | `qwen27` | `qwen3.8-27b` |

   `mistral` already matches.
2. **Style label.** `csv_long` is given to every CSV row, whatever its length. In `worlds/data/select_rows.py`, keep CSV prompts of 6 words or fewer outside the 33% style cap, and leave longer ones out of this run.
3. **Keep the strict held-out scan as it is.** Loosening the "crown" rule adds very little.
4. **Token caps never fire**, because `tok_*` is empty on every row. Count tokens before training.
5. Add a test for 1 and 2, then run `select_rows --contamination`. It must show 0 exact matches and 0 held-out hits.

## 4. Test the thinking setting [lead: Modal spend]

Run base and checkpoint 114 on the same 100 prompts, at `none`, `low`, `medium` and `high`. Checkpoint 114 is for this test only.

```bash
python -m worlds.eval.run_item_eval --engine vllm --model <model> --n 100 --split held_out \
  --gen_seed 0 --seed 0 --max_new_tokens 15000 --temperature 0.7 --concurrency 48 \
  --visual none --reasoning_effort low --out <dir>
```

- First check on a few prompts that the setting changes the token count. We have not confirmed that the server applies it.
- Compare valid rate, composite, mean tokens and cap hits.
- Pick one setting, then use it for **both** base and trained, in training and in eval. Anything else is not a fair comparison.

## 5. Train two versions [lead: Modal spend]

| Run | Data |
|---|---|
| **A** | The 1,719 rows |
| **B** [lead: TRELLIS rule] | The same rows plus short TRELLIS items, at most 20% of the total |

- Keep the Dec 9 recipe otherwise (rank 16, learning rate 1e-4, 2 epochs, seed 42), so the data is the main change.
- Run B needs a new `DECISIONS.md` row first. If there is no yes in time, run A alone.
- TRELLIS items for B: at most 60 commands, shape overlap (IoU) of at least 0.9 and colour match of at least 0.8 with the original, valid in our checker, then the same held-out scan and blind 1-5 judging rubric as other rows. The Dec 13 judge for this cohort is GPT-6 Luna (Codex), recorded on each score, because the Claude login expired and Sarnavo approved another available judge. In a 170-item sample, 45% of the CSV items and 65% of the probe items passed the overlap and colour limits. The checked export is made by `pipeline/trellis_short.py` and `pipeline/trellis_finalize.py`.
- After each run, check 50 seed-0 prompts. If cap hits are well above base, stop and report before a full eval.

## 6. Final numbers

- Choose between A and B on **seed 0 only**.
- Then run base and the winner on **seeds 1, 2 and 3**, 300 prompts each. 900 prompts reliably show a gain of about 0.06. A gain of 0.036 would be about a coin flip.
- Do not add a tolerant parser or a retry to the headline eval.
- If the trained model does not win, report that honestly with the failure analysis.

## 7. Who does what (proposed, IST)

| When | Rupam | Sarnavo |
|---|---|---|
| Sunday morning | Section 1, then the thinking test | Section 3 data fix, short TRELLIS items |
| Sunday midday | Train A, then B | Read 100 training rows |
| Sunday evening | Seeds 1 to 3 for base and the winner | Blind vote on block pictures |
| Monday by 10:00 | Final code and logs pushed to `work` | Writeup, manifest, public fork |

If you change anything here, add a row to `DECISIONS.md` in the same commit.
