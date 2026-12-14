# Step 04 (Stage 1): new prompts and items (starts the first night)

**Money.** Stage 1 (steps 03 to 06) has a $5 cap: Vibe and the Claude subscription cost nothing here, the Mistral API is a small fallback, replay rows are about $2. The third maker spends Meta partner credit, not this budget, and still needs the lead's word. Nothing here needs a GPU, so makers may start before the Stage 0 gate.
**Goal.** Training prompts that look like the eval's: about 2,000 short generator prompts on the 240 train nouns, plus about 900 short prompts on nouns taken from the CSV, each with 2 to 4 maker items and a blind Opus pick.
**Why.** The eval asks short generator prompts on held-out nouns. Today only 113 such prompts have teacher items [M]. The 2,000 CSV prompts are long and odd, and only 878 of them name a generator noun [M].
**Scripts needed:** S1 `blocklist.py`, S4 `make_prompts.py`, S5 `csv_nouns.py`. Makers and the judge reuse `pipeline/csv_rebuild/run_maker.py` and `pipeline/csv_rebuild/judge_candidates.py`.
**Output folder:** `$ITEMS_DATA/gen-rebuild/`.

## 1. Who writes what (the Claude line)

- Prompt text: written by the generator's own phrase code (`worlds/gen/item_prompts.py`, imported, not edited). Our code is allowed to write prompts (`competition/PLAN.md`, "Who may generate what").
- CSV nouns: named by Mistral Large 4, not by an agent. The lead approves the list.
- Items: Mistral Large 4 through Vibe, plus one more allowed maker. The probe set's Claude rows (opus/sonnet/haiku) also train, named in `teacher_model` (lead's decision Dec 8). New items are never written by an agent.
- Picking: Opus, blind, a 1 to 5 score. Its words are not read by anything downstream.
- The blocklist (a filter, not a row) is drafted by the agent and approved by the lead.

## 2. Tasks

### 4.1 The blocklist (agent drafts in 30 minutes, **lead approves** in 15)
- File: `worlds/data/blocklist.json`. One entry per held-out noun: `{"noun": "go-kart", "forms": ["go kart", "gokart", "go-karts", "kart"], "near": ["karting"], "ask": []}`.
- `forms`: plurals and spellings. `near`: other names for the same thing and phrases that hold the word (for example `rhinoceros`, `aubergine`, `spanner`, `fiddle`, `streetcar`, `bedside table`, `weeping willow`, `timber wolf`, `fighter jet`, `beanbag`, `clocktower`, `hotdog`, `starship`). `ask`: unsure cases for the lead (for example `kayak` for canoe, `tiara` for crown, `hatchet` for axe, `muffin` for cupcake).
- Done check: `python3 -c "import json;B=json.load(open('$REPO/worlds/data/blocklist.json'));print(len(B))"` prints `60`, and the lead has moved every `ask` entry into `near` or deleted it.
- Stop and ask: always. The lead signs off on this list.

### 4.2 Generator prompts (agent, 10 minutes, no model call)
```bash
cd "$REPO"
uv run -q --no-project --python 3.12 --with numpy python -m worlds.data.make_prompts generator \
  --per-noun 8 --seed-base 1000 --out $ITEMS_DATA/gen-rebuild/gen
```
- What it does: for each of the 240 train nouns it keeps 1 bare prompt and 7 different prompts with modifiers, drawn with `build_item_prompt(seed, index, "train")` for seeds 1000 and up until each noun has its 8. It never uses seeds 0 to 99 and never the `held_out` split. It writes `prompts.jsonl` (all fields of `ItemPrompt`, id like `gen-1000-train-57`, plus `bare: true/false`) and three maker files `prompts.c1.jsonl`, `prompts.c2.jsonl`, `prompts.c3.jsonl`: the same prompts, each rotated by 3 places, because `item_teach` picks its 3 examples from a prompt's position (the trick `pipeline/csv_rebuild/recheck_prompts.py` uses). `bare.jsonl` holds the 240 bare prompts for the extra item.
- Done checks: `wc -l $ITEMS_DATA/gen-rebuild/gen/prompts.jsonl` prints `1920`. `python3 -m worlds.data.blocklist --scan-prompts $ITEMS_DATA/gen-rebuild/gen/prompts.jsonl` prints `0 hits`. No two lines share a `text`.
- If a noun cannot reach 8 different prompts in 200 seeds: keep what it has and log the noun.
- Why 8 per noun and bare prompts get more items: the generator makes bare prompts 40% of the time (`MIX` in `item_prompts.py`), but there are only 240 different bare prompts. Step 05 keeps up to 3 items for a bare prompt.

### 4.3 Makers on the generator prompts (starts the first night, runs 10 to 14 hours [U])
From `HP`, detached, the pattern of `pipeline/csv_rebuild/full_run.sh`:
```bash
cd "$REPO"
export SUBS_VIBE_DAILY=12000 SUBS_VIBE_PARALLEL=4 PYTHONDONTWRITEBYTECODE=1
PY="uv run -q --no-project --python 3.12 --with numpy python"
R=$ITEMS_DATA/gen-rebuild; mkdir -p $R/cand $R/logs
for k in 1 2; do
  nohup $PY -m pipeline.csv_rebuild.run_maker --prompts $R/gen/prompts.c$k.jsonl --out $R/cand/mistral-$k \
    --provider vibe --critiques 0 --workers 4 --env-file .env >> $R/logs/mistral-$k.out 2>&1 &
done
nohup $PY -m pipeline.csv_rebuild.run_maker --prompts $R/gen/bare.jsonl --out $R/cand/mistral-3 \
  --provider vibe --critiques 0 --workers 4 --env-file .env >> $R/logs/mistral-3.out 2>&1 &
```
- When a run ends, start the same line again once (it skips done ids), then once with `--provider mistral --workers 8` for what Vibe could not do (API, live price, about 1.4 cents an item [L: the lead's CSV-rebuild notes (not in the repo)]).
- Third maker, 1 item on the 240 bare prompts and on the first 760 others (`head -n 760`), chosen by T6. Default Muse Spark:
  `nohup $PY -m pipeline.csv_rebuild.run_maker --prompts $R/gen/prompts.c3.jsonl --limit 1000 --out $R/cand/third-1 --provider meta --critiques 0 --workers 16 --env-file .env >> $R/logs/third-1.out 2>&1 &`
  (put the bare prompts first in `prompts.c3.jsonl`; `make_prompts` does that). **Stop and ask the lead before this line**: it spends Meta credit, about $30 [U].
- Done check: `wc -l $R/cand/mistral-1/rows.jsonl $R/cand/mistral-2/rows.jsonl $R/cand/mistral-3/rows.jsonl` reaches 1920, 1920, 240. Share of rows that hold an item: `python3 -c "import json,sys;R=[json.loads(l) for l in open(sys.argv[1])];print(sum(bool(r.get('item')) for r in R)/len(R))" $R/cand/mistral-1/rows.jsonl` prints 0.97 or more after the second pass (first tries were 88.9% valid in the CSV run [L]).
- Note: `run_maker.py` keeps its API spend ledger in `$ITEMS_DATA/csv-rebuild/state/api_spend.jsonl` and stops Mistral API calls at `CSV_API_CAP` dollars (default 70). $4.53 is used so far [L].
- If Vibe reports a usage limit: the guard rests for an hour and the run can be started again. If it happens twice, move that candidate to the API and tell the lead the cost.
- `--critiques 0` means checker repairs only. The checker's messages are code, not a model's words.

### 4.4 CSV nouns (agent runs, **lead approves the list**; about 1 hour)
```bash
cd "$REPO"
uv run -q --no-project --python 3.12 --with numpy python -m worlds.data.csv_nouns \
  --prompts $ITEMS_DATA/csv-rebuild/prompts.jsonl --provider mistral --model mistral-large-4-0 \
  --env-file .env --out $ITEMS_DATA/gen-rebuild/csvnoun/nouns-raw.jsonl
```
- What it does: asks Mistral, 50 prompts a call, for the head noun (1 to 3 words) of each CSV prompt. Code then drops: generator nouns, blocklist hits, nouns seen in only one prompt, and vague heads (`frame`, `unit`, `set`, `model`, `piece`, `stand`, `box`, `block`, `cluster`, `module`). It takes each noun's grid as the most common grid of its CSV prompts and writes `nouns.json`: `[{"name": "airship", "grid": 32, "csv_prompts": 16}, ...]`.
- Expect 250 to 350 nouns [U]. A crude count found about 580 new head words, about 210 in two or more prompts [M].
- **Lead:** open `nouns.json`, delete what does not belong, save. Done check: the lead says so in chat.
- Cost: about 40 Mistral calls, under $1.

### 4.5 CSV-noun prompts and their makers (agent, runs 4 to 6 hours [U])
```bash
cd "$REPO"
uv run -q --no-project --python 3.12 --with numpy python -m worlds.data.make_prompts nouns \
  --nouns $ITEMS_DATA/gen-rebuild/csvnoun/nouns.json --per-noun 3 --seed-base 2000 --out $ITEMS_DATA/gen-rebuild/csvnoun
```
- It writes 1 bare prompt and 2 prompts with modifiers per noun, with the generator's own phrase code and modifier lists, into the same file layout as task 4.2 (`prompt_style: csv_noun_short`, no `category`, `shape` or `colour_family`).
- Makers: the task 4.3 lines with `$R/csvnoun/prompts.c1.jsonl` and `.c2.jsonl` into `$R/cand/noun-mistral-1` and `-2`.
- Done check: prompt count is 3 x the noun count, `0 hits` from the blocklist scan, and both candidate folders reach that count.

### 4.6 Blind picking (agent runs, Opus picks; about 2,900 calls, about 10 hours at 3 at once [U])
Start as soon as items land, and run it again as more arrive (judged ids are skipped; `--complete` waits for every maker of a prompt):
```bash
cd "$REPO"
SUBS_CLAUDE_DAILY=4000 uv run -q --no-project --python 3.12 --with numpy python -m pipeline.csv_rebuild.judge_candidates \
  --prompts $ITEMS_DATA/gen-rebuild/gen/prompts.jsonl --out $ITEMS_DATA/gen-rebuild \
  --cand m1=$ITEMS_DATA/gen-rebuild/cand/mistral-1 --cand m2=$ITEMS_DATA/gen-rebuild/cand/mistral-2 \
  --cand m3=$ITEMS_DATA/gen-rebuild/cand/mistral-3 --cand third=$ITEMS_DATA/gen-rebuild/cand/third-1 \
  --tag opus --workers 3 --complete
```
and the same for `csvnoun/prompts.jsonl` with `--cand m1=.../noun-mistral-1 --cand m2=.../noun-mistral-2 --tag opus-noun`.
- Done check: `wc -l $ITEMS_DATA/gen-rebuild/judge-opus.jsonl` reaches 1920 and `judge-opus-noun.jsonl` reaches the noun prompt count. What is not judged by the data freeze stays out.
- The judge draws pictures with the current low-poly style. Record `judge_picture: level3` for these rows. Scores from the CSV rebuild used the older style and are not on the same scale [L: `competition/DECISIONS.md`, Dec 7 low-poly row].
- If Claude hits a usage limit: the guard rests. Fallback on the lead's word: `--model claude-sonnet-5-5 --tag sonnet` (still pick only). [U: check the exact model id with `python -m worlds.gen.subs status`]

### 4.7 External datasets, converted by code (agent; lead's decision Dec 8)
- **What:** the "allowed" rows of `$ITEMS_DATA/scrape/02-datasets/datasets.jsonl` (licenses MIT / Apache-2.0 / CC-BY only; "skip" and "ask" stay out). New script S17 `convert_external.py` (spec in `scripts-to-write.md`):
  - ccore ThreeJS-3D-Scenes v1/v2/mirrors and saidutta69 Extended have a `voxel` array per row: load the grid, map colours to the nearest `PALETTE` block, split into connected bodies (`find_bodies` in `worlds/items/voxels.py`), and write each body as greedy box commands (`box`/`sphere`/`round` per body bounding shape) — pure code, values derived from the voxel grid, re-checked with `check_item_voxels` + `grade_item`; rows that fail the gate are dropped and counted.
  - Fable-Kawaii-3D-ThreeJS holds three.js HTML: render headless (existing `worlds/items/render.py`) and voxelize at grid 16/24/32, or parse primitive calls directly; same gate.
  - BlendNet instructions and `$ITEMS_DATA/scrape/03-real-prompts/prompts-raw.jsonl` (208,966 prompts) are **prompt sources only**: blocklist-scan every prompt first (0 hits required), then send the clean ones to the makers like any other prompt. Never a row as-is.
- **Master-table fields:** `set: ext`, `source_file` = dataset id, `source` = dataset id, `license` from `datasets.jsonl`, `teacher_model` = the dataset's upstream generator as recorded there, `prompt_credit` = "public dataset <id>". `judge_score` etc. stay null until the judging pass (step 03 rule: organize first, judge later).
- **Caps:** ext rows at most 20% of train rows (a rule in step 05), per-dataset cap 5,000 rows.
- **Done check:** the build report prints rows per dataset, gate pass rate, and `0` blocklist hits in every ext prompt; every ext row has `source` and `license`.

### 4.8 Fold the new items into the master table
Run step 03 tasks 3.2 to 3.4 again. `build_master.py` reads `$ITEMS_DATA/gen-rebuild` too.

## 3. Numbers to expect (all [U])

| | Prompts | Items | Kept at score 4 or more |
|---|---|---|---|
| Generator | 1,920 | about 5,100 (1,920 x 2 + 240 + 1,000) | about 1,900 rows |
| CSV nouns | about 900 | about 1,800 | about 700 rows |

On the CSV prompts 39% of Mistral items scored 4 or 5, and the best of 2 reached 4 or more on about 63% of prompts [M from `groups.jsonl`]. Short prompts are probably easier.

## 4. If it fails, and when to stop

| Problem | Fix |
|---|---|
| Makers slower than planned | Keep going. The freeze takes what is judged. Cut order: third maker, CSV nouns, the second Mistral item |
| First-try valid rate under 70% for a maker | Stop that maker, tell the lead |
| A prompt file shows a blocklist hit | Do not send it to makers. Fix `make_prompts` |
| A maker's item copies a teacher example (same noun as one of the 12 examples: bed, dog, sports car, sailboat, steam train, table lamp, house, tree, chair, electric guitar, bird, cherry tree) | Step 03 marks it (`example_copy`), step 05 drops it |
| Judge calls run out | Unjudged prompts stay out. Never fall back to "valid means good" |

| Task | Owner | Time | Cost |
|---|---|---|---|
| 4.1 | Agent drafts, lead approves | 45 min | 0 |
| 4.2, 4.5 | Agent | 30 min | 0 |
| 4.3 | Makers, agent watches | 10 to 14 h | Vibe (Pro login), API fallback a few dollars, third maker about $30 |
| 4.4 | Agent runs, lead approves | 1 h | under $1 |
| 4.6 | Agent runs, Opus picks | about 10 h | about 2,900 Claude calls |

Links: `worlds/gen/item_prompts.py`, `worlds/gen/item_teach.py`, `pipeline/csv_rebuild/run_maker.py`, `pipeline/csv_rebuild/judge_candidates.py`, `pipeline/csv_rebuild/full_run.sh`, the lead's CSV-rebuild notes (not in the repo).
