# Step 05 (Stage 1): choose rows, clean, cap; seeds; what deciding on seed 0 costs

**Goal.** Mark every line of `master.jsonl` with `split` (`train` or `excluded`) and `use` (`sft`, `pair_chosen`, `pair_rejected`, `replay`, `none`), by fixed rules, in a fixed order. Code only.
**Script:** S6 `select_rows.py`. **Input:** `TDP/data/master.jsonl`. **Output:** `TDP/data/selected.jsonl` (same lines, fields filled) and `TDP/data/selection-report.json`.
**Decided Dec 7:** all 240 train nouns go into training. There is no validation-noun set. The held-out scan stays strict ("crown" as a part label included).

## 1. The rules, in the order the script applies them

A row that fails a rule gets `split: excluded` and the rule's name in `exclude_reason`. Later rules skip it.

| # | Rule | Reason name | Detail |
|---|---|---|---|
| 1 | Comparison rows out | `comparison_only` | TRELLIS / gen3d rows only; Claude-made rows are trainable since Dec 8 (named in `teacher_model`) |
| 2 | Claude critic out | `claude_critic` | `critic_model` names a Claude model (none today; the check stays) |
| 3 | Must pass the checker | `invalid` | `valid` is false. Failed tries are kept apart for pairs (step 06) |
| 4 | Held-out scan, strict | `held_out:<word>:<field>` | Any entry in `held_out_hit`, whatever the sense of the word |
| 5 | Example copy | `example_copy` | `example_copy` 0.8 or more |
| 6 | Terrain out for now | `terrain` | `prompt_style` is `terrain` |
| 7 | Token caps | `over_token_cap` | `tok_answer` over 2,500, or `tok_thinking` over 4,000, or `tok_prompt + tok_thinking + tok_answer` over 6,500 |
| 8 | Judge score | `score_below_4`, `unjudged` | Teacher rows need `judge_score` 4 or 5. Mini rows need a Sol score of 4 or 5 |
| 9 | Dedup | `duplicate_of:<row_id>` | Same prompt (text lower-cased, article dropped, same grid) and voxel overlap 0.9 or more: keep the higher score, then the higher `structure` |
| 10 | Per prompt | `prompt_cap` | Keep up to 2 items (3 for a bare generator prompt). Order: higher score, then a maker not yet kept for this prompt, then higher `structure` |
| 11 | Per noun | `noun_cap` | At most 15 train rows per noun (generator noun, or the CSV noun from step 04). Keep by score, then at random with seed 42 |
| 12 | Maker share | `maker_cap` | If one model holds over 60% of train rows, drop its rows that have a kept sibling from another maker on the same prompt, lowest score first, until it is at 60% or nothing more can go. Never push another rule to bend. Report the final share |
| 13 | Style mix | `style_cap` | `csv_long` rows at most 33% of train rows: drop at random with seed 42, lowest score first |
| 14 | External cap | `ext_cap` | `set: ext` rows at most 20% of train rows (lead's decision Dec 8): drop at random with seed 42, lowest score first |

Then `use` is set: `sft` for kept teacher rows and kept Mini rows, `none` otherwise. Pairs are marked in step 06.

Why these numbers:
- **Score 4 or more, up to 2 per prompt.** More distinct good answers help small models [V: https://arxiv.org/abs/2308.01825], but more different prompts help more than more answers per prompt [V: https://arxiv.org/abs/2411.15124, section 5.3 heading]. 3,553 CSV candidates score 4 or 5 over 1,938 prompts [M].
- **Token caps.** One H200 fits rows up to about 9.8k tokens (`examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`). Halo drops rows over `max_length` without cutting them (`agent-docs/data/dataset-formats.md#sft`), so we drop them ourselves and count them.
- **15 per noun, 60% per maker, 33% long CSV.** My choices [U], to stop "bed" (67 rows), "table" (65), "dragon" (58) and one maker's style (Mistral made 86% of kept rows) from dominating [M].
- **Strict held-out scan.** The lead's decision. It drops 187 of the 2,000 kept CSV rows, 159 of them for `crown` as a part label [M]. Rule 10 often finds another clean item for the same prompt.

## 2. Seeds (who owns which)

| Seed | Use |
|---|---|
| Generator seeds 1000 and up, `train` split | Training prompts (step 04) |
| Generator seed 0, `held_out` | **Every decision**: thinking arm, epoch, SFT against DPO, SMPO and extra SFT |
| Generator seeds 1, 2, 3, `held_out` | **The report only**: the base, and the frozen model after the freeze. Seed 1 is also the budget test of the base |
| Sampling seed | Derived from the generator seed in every eval run |

## 3. What deciding on seed 0 costs, and how we limit it

Said plainly:
- With no validation nouns, nothing inside training tells us about overfitting. Every choice is made by scores on seed 0, and seed 0 asks about the same 60 held-out nouns as the report seeds and as the judges' fresh seeds. The prompts differ. The nouns do not.
- So the model we keep is, a little, the one that happens to do well on those nouns. Its seed 0 score is too rosy: picking the best of about 10 scored candidates lifts the winner's seed 0 number by a few points of noise [U]. The report seeds are fresh prompts, so the effect there is smaller, but they are not fully independent of our choices.
- What we can still say: no held-out noun was ever in training. What we cannot say: that no decision ever looked at those nouns.
- What it buys: about 10% more nouns in training (24 nouns, 3 per category).

How we limit it (all of these are rules, not hopes):
1. **Seed 0 only.** No trained model is run on seeds 1, 2 or 3 before the model freeze. `quick_eval.py` refuses those seeds for any model but the base unless `TDP/data/frozen.json` exists (S14).
2. **Rules fixed first.** The thresholds of `PLAN.md` section 4 were written before any run. They do not move.
3. **Count the looks.** Every scored model on seed 0 gets one line in `TDP/data/seed0-looks.md` (time, model, valid rate, composite). The count goes in the writeup.
4. **Only whole-set numbers decide.** Nobody reads which held-out nouns or categories failed on seed 0 and then changes prompts, nouns or data to fix them. Reading failures by checker code is fine. Reading them by noun is not.
5. **Keep only clear wins.** A candidate replaces the current model only when its paired interval is above 0, so a noise-level edge is not adopted.
6. **Seed 0 is never a headline number.** It is reported apart, named as the tuning seed.
7. **The writeup says all of this.**

## 4. Tasks

### 5.1 Select
`cd "$REPO" && uv run -q --no-project --python 3.12 --with numpy python -m worlds.data.select_rows --master $ITEMS_DATA/training-data-plan/data/master.jsonl --out $ITEMS_DATA/training-data-plan/data/selected.jsonl --report $ITEMS_DATA/training-data-plan/data/selection-report.json`

Done checks (the script prints them and exits non-zero if one fails):
1. No train row has a `held_out_hit`, `comparison_only`, or a Claude **critic** (Claude makers are allowed and named, Dec 8).
2. Every one of the 240 train nouns that has at least one kept row is listed with its row count. Nouns with no kept row are listed apart (they need more items or more judging).
3. The report lists rows by `exclude_reason`, by `prompt_style`, by maker, by score, by category.
4. Shares: `csv_long` at most 33% of train, top maker printed.

Expected on **today's** data alone (before step 04 adds rows) [U]: about 2,200 to 2,600 train rows, nearly all `csv_long`, Mistral near 80%. That set feeds the two thinking arms. After step 04: about 4,800 to 5,500 train rows, about half generator-style.

### 5.2 The contamination table (for the writeup and the dataset card)
`python3 -m worlds.data.select_rows --contamination --selected $ITEMS_DATA/training-data-plan/data/selected.jsonl --eval-seeds 0-9 --n 300 --out $ITEMS_DATA/training-data-plan/data/contamination.json`
- It makes the held-out prompts for generator seeds 0 to 9 with `generate_item_prompts(seed, 300, "held_out")` and compares them with every train prompt.
- It reports: exact text matches (must be 0), train prompts naming a held-out noun or near name (must be 0), and prompts that match once the noun is removed (expected to be many: "a cute green wrench" and "a cute green screwdriver" share a pattern by design; say so).
- Done check: the first two numbers are 0. If not, stop and ask.
- Note: n-gram matching misses reworded items [V: https://arxiv.org/abs/2311.04850]. That is why the scan uses a hand-approved near-name list and not only string overlap. Removing near duplicates also cuts memorised text [V: https://arxiv.org/abs/2107.06499].

### 5.3 The lead reads 100 rows
- S12 `sample_page.py` writes `TDP/data/sample-100.html`: 100 random train rows (seed 7), each with prompt, maker, score, Parts line, item and a render.
- Open it in a local browser (`open` on macOS, `xdg-open` on Linux). No Claude artifact, no public link.
- **Lead:** read them as a judge would. Anything odd goes back as a rule change, not a hand edit.

## 5. If it fails

| Problem | Fix |
|---|---|
| Too few rows (under 1,500 train) | Print the report by `exclude_reason`. The usual cause is `unjudged`: wait for the judge or freeze smaller |
| Maker cap cannot reach 60% | Expected while only Mistral has many rows. Report the share. Do not drop good prompts to force it |
| A held-out hit in train | Stop. Fix the blocklist or the scan, rebuild |

| Task | Owner | Time | Cost |
|---|---|---|---|
| 5.1, 5.2 | Agent | 10 min to run (2 to 3 h to write and test S6) | 0 |
| 5.3 | Lead | 20 min | 0 |
