# World builder: the process (for people and agents)

Team file. Dec 4, 2026. Read `AGENTS.md` first (the competition rules), then this. The fuller plan with targets and days is kept by the lead outside this repo; this file is what everyone who works in this repo needs.

## What we build
A LoRA adapter for `thinkingmachines/Inkling-2-Mini` (track `ft-inkling`) that turns a text prompt into a **world plan** (`world.v1` JSON). Our solver places the plan, our compiler turns it into a three.js scene, our grader scores it. Static worlds: terrain, sky, scattered nature, objects from a library or built from primitive parts (~15% of prompts), relations ("cabin facing lake"). Objects and parts carry a `material` preset (wood, stone, metal, glass, grass, sand, water, snow, brick, plastic, fabric) that the compiler turns into a three.js material; the model only names it. Input is text only; image input is future work.

## The five stages

### 1. Exam first: the grader and the prompt generator
`worlds/grader/` scores a plan in pure Python (numpy, torch, open models downloaded at run time, no API keys):
- **Gates** (score 0): invalid JSON, unknown item, bad numbers, over caps.
- **World checks**: grounded, no floating or overlapping parts, metre-scale sizes per category, scatter density in band, every prompt noun present, no held-out items.
- **Render score**: a small ray caster renders 4–6 views; SigLIP 2 picks the right prompt among 16 look-alikes. Eval adds VQAScore with an open Qwen-VL. Training never sees the eval scorer.
- Scores multiply. Floors on part count, scale scored separately, no text shapes.

`worlds/gen/prompts.py` makes prompts from a seed: world type × details. Train types: room, street, forest, mountain lake, desert, beach. **Held out (never in training):** village, snow. Held-out types use only items and presets that also appear in training types (snow terrain also shows on mountain peaks), so the fresh test checks combining, not unseen words. The judges run this generator with new seeds.

Calibration before anything else: 20 good worlds vs 20 broken copies. Good must rank above broken.

### 2. Dataset
5,000–6,000 rows of `prompt → (short thinking, plan)`, each row ≤ 8k tokens in Inkling's chat format.
- ~40% from our **procedural templates** (`worlds/gen/templates/`): correct by construction.
- ~60% from **open teacher models**, 2–3 candidates per prompt, best grader-passing one kept.
- **Converted ccore scenes**: rows from `ccore/ThreeJS-3D-Scenes` (v1) and `ccore/ThreeJS-3D-Scenes-v2` (both MIT), turned from HTML into `world.v1` plans and kept only if the plan passes the grader. Their share is set after a conversion test. Credited in `builds_on`, the dataset card and the writeup; `teacher` says `MiniMax M3.1 Flash via ccore` (v1) or `unstated, via ccore` (v2).
- Dedupe (Halo's `scripts/before_training/deduplicate_dataset.py`), decontaminate against test and fresh sets, keep `source`, `teacher`, `score`, `seed` columns on every row.

### Design rules and thinking
`worlds/gen/design.py` holds 10 design rules (one focal point, depth, clusters not grids, real scale, things relate, sensible facing, mood matches sky, every named thing present, busy middle and calm edges, library first) and the shape of the model's thinking: at most 8 short lines, one per step, `Scene`, `Focus`, `Layout`, `Fill`, `Scale`, `Check`, then the plan (about 200 tokens of thinking; the plan stays at most 1.5k). Teachers and the refiner get the rules; `check_thinking` filters rows whose thinking skips steps.

### Where model calls come from
- Bulk teacher data: API credits (Mistral, Meta, Nebius, OpenRouter).
- Claude and Codex subscriptions (`worlds/gen/subs.py`): the frontier comparison only (plans scored, never kept for training). The refiner is an API teacher (Mistral Large or DeepSeek). Every call is logged with tokens; daily caps (120 Claude, 80 Codex calls by default) and an hour's rest after a usage limit; `python -m worlds.gen.subs status` shows today's use. A Codex call carries about 29k tokens of built-in instructions, so Codex is used sparingly.
- Every row names its model and version in `teacher`, whichever route it came by.

### Checking the grader against people
About 50 held-out prompts, each with worlds of mixed quality: converted ccore scenes and good three.js examples, teacher plans, and broken copies. The lead and Rupam pick the better of two worlds, blind, about 100 pairs each, on a local A/B page (also used for the bake-off and the final comparison). The grader must pick the same winner about 75% of the time before GRPO uses it; otherwise the grader is fixed first. The agreement goes in the writeup.

### 3. Training (Halo on Modal, one H200)
- **SFT**: from `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`. LoRA r16 on attention, packed rows, `max_length` 8192, LR 1e-4, 2 epochs, seed 42, 5–10% UltraChat replay. Config lives in `worlds/train/sft.yaml`.
- **Offline GRPO**: 1,000 unseen prompts × 8 samples from the SFT model, graded, then `OfflineGRPOTrainer` (`worlds/train/grpo.yaml`). Round 2 if time.
- Inkling-2-Mini limits: one-GPU LoRA, rows ≤ ~10k tokens, offline RL only, thinking can't be switched off (so we train short thinking).
- Fallback: SFT alone ships. Second fallback: Qwen3-4B on `ft-hf` with the same data and grader.
- Optional experiment after SFT works: Halo's `self-distill` (the same model, shown the gold plan as a hint, is the teacher; one H200, about 2x the step cost). Kept only if it beats plain SFT on the eval. Logit distillation from Inkling 2 Small is out: both models must sit on the same GPUs and Small alone needs 2+ B300s.

#### Reward (what offline GRPO maximises)
`reward = gates × world × render^a × length × white_circle`, each factor in [0, 1], multiplied so no single term can be gamed.
- **Gates**: any checker error (`worlds/format/schema.py`) gives 0. Each warning multiplies by 0.9.
- **World**: after the solver: grounded, no overlaps, sizes inside each item's band, scatter density in band, every prompt noun present (counted from `use` and `name` only, one noun per object, never from `id`), counts close to the prompt's.
- **Render**: SigLIP 2 R-precision over 16 look-alike prompts. Its weight `a` is set by the day-1 calibration, and drops to 0 if SigLIP can't rank good worlds above broken ones.
- **Length**: full credit up to a token budget (thinking + plan), sloping down after it, for the token target.
- **White Circle**: one checklist term, GRPO only, never in the eval.
- **Audit** before each GRPO round ends: read the 20 top-scoring plans by eye; a high score on a bad world means the reward has a hole, fixed before the next round.
The eval uses the same gates and world checks, plus VQAScore with an open Qwen-VL that training never sees.

#### Watching runs
`worlds/train/plot_run.py` reads Halo's `run.log` and draws the curves as a local HTML page after each run (no W&B).
| Run | Healthy | Going sideways | Do |
|---|---|---|---|
| SFT | Loss falls fast, then flattens; held-out loss follows; `grad_norm` steady | Held-out loss rises while train loss falls (overfitting); loss flat from the start; `grad_norm` spikes or NaN | Stop at the best held-out step or cut epochs; check the data and chat template; lower the LR |
| Offline GRPO | Mean reward rises slowly; reward spread within groups stays above 0; output length steady or falling | Reward up but eval down (reward hacking); length explodes; groups with identical scores (no signal; Halo stops after `zero_gradient_round_limit`); loss NaN | Audit and fix the reward; `kl_beta` around 0.05 or a lower LR; drop degenerate groups |
A job with no new log line for 10 minutes is stopped and investigated (`SETUP.md`).

### 4. Comparison
Side analysis, held-out prompts only: Claude Opus 5.5 and OpenAI's top model (subscriptions), Mistral Large 4, Gemini and Inkling 2 Small (APIs) against Inkling-2-Mini before training, after SFT and after GRPO; scored by the offline grader, the blind A/B page and a vision model on the renders. The headline stays the offline eval below.

`python worlds/eval/run_eval.py --model <hub id or adapter> --seed N --gen_seed N --out <dir>`: 200 fresh prompts on held-out types, transformers generation (vLLM optional), grader, JSON + table. Base vs tuned, 3 seeds, paired by prompt, bootstrap confidence intervals. Also: tokens per world, general check (IFEval + a GSM8K sample), contamination table, a frontier VLM blind preference as side analysis only.

### 5. Publish
Adapter, datasets and eval data on HuggingFace with cards ("for the White Circle Halo Competition", licence, how made, writeup link). Writeup on a HF Space or Lovable (Lovable counts for "Best use of Lovable"). Partner platforms to report with what ran and how much: Modal, White Circle, Nebius, Mistral, Meta, Firecrawl, Tavily, Lovable. X post. Demo Space with a three.js viewer, base vs tuned. Manifest and `SUBMISSION.md` filled. Trajectories scrubbed with trufflehog and attached. `final_review: true` only on the lead's word.

## Who may generate what (data provenance)
| Source | Training data? | Why |
|---|---|---|
| Our procedural templates and generators (code written with Claude Code or Codex) | **Yes** | The data comes from our program, not from a model's text |
| DeepSeek V4.x, GLM-5.x, Apache-licensed Qwen, Mistral Large 4, Inkling 2 Small | **Yes** | Terms allow it (DeepSeek says so explicitly). Name each in `generated_with` |
| Claude (any) | **No, not in rows** | Anthropic's safeguards stopped Claude agents asked to write teacher rows (Dec 5, `reasoning_extraction`). Claude writes code, the grader, analysis and the writeup; at most a scored comparison point, nothing kept for training |
| OpenAI (GPT) | **Yes, named** | Competition partner; its credit page lists "data generation and labelling". `teacher` names the exact model and version |
| Meta models (Meta Model API) | **Yes, named** | Competition partner; same "data generation and labelling" line. Check the chosen model's licence before the first run: Llama licences require "Llama" at the start of a model trained on their outputs, so prefer non-Llama models |
| MiniMax, via the ccore datasets only | **Yes, credited** | The ccore datasets are MIT and ccore generated them, not us. Our earlier ban was stricter than the competition (Terms §4.2 asks for licence-permitted use and attribution). We do not call MiniMax ourselves |
| Gemini | **Yes, named** | Lead's call (Dec 4). Google's terms bar building competing models; we judge a small 3D-plan model is not one. Rows are named, so they can be removed if that changes |
| Scraped three.js code (Tavily finds licensed pages and repos, Firecrawl scrapes them) | **Yes, open licences only** (MIT, Apache, BSD: three.js examples, permissive GitHub repos) | Used as reference for the library, converted to `world.v1` plans, and for prompt vocabulary. Each row keeps `source` URL and `license`; unlicensed code is skipped; sources credited in `builds_on` |
| Non-commercial 3D datasets | Ideas only (object names), never shapes | Licence travels with the shapes |
Every row carries `source` and `teacher`. The judges read 100 rows and ask where they came from.

## Where things live in this repo
```
competition/            manifest, SUBMISSION.md, this file, SCRAPING.md (who scrapes what)
worlds/format/          world.v1 checker (schema.py, pure stdlib), catalog.json, prompt guide (guide.py), 2 example worlds
worlds/solver/          relations → positions on terrain
worlds/compiler/        plan → three.js (and the studio .tsx)
worlds/grader/          gates, world checks, ray caster, SigLIP / VQAScore scorers
worlds/gen/             prompt generator, templates, teacher pipeline, filters
worlds/train/           Halo configs (sft.yaml, grpo.yaml), launch notes
worlds/eval/            run_eval.py, general check, stats
worlds/demo/            viewer Space source
```
No markdown outside `competition/`, Halo's doc trees and root files (Halo's rule). Notes go in docstrings or in `competition/`.

## How we work here
- Branch `work` descends from Halo's `competition` branch. Never branch from `main`. Push often: the App records what it sees, every ~30 minutes.
- Commits are signed by the person committing. No secrets, ever: check `git diff --cached` before each commit. Tokens live in Modal secrets or a local `.env` that is git-ignored.
- Everything runs on Modal (`whitehalo==1.3.0`, never `pip install halo`). Nothing trains on a laptop.
- Keep your Claude Code or Codex sessions: they are the trajectories.
- Team: `0xSarnavo` (lead), `rupam-04`. Four people at most, and everyone who commits counts.
- Questions about rules: `AGENTS.md` decides, then the Terms. Loopholes are reported to halo@whitecircle.ai, never used.
- **Every change to the plan, model, data rules, eval or schedule gets a row in `DECISIONS.md`** in the same commit: date, who (person, and agent + model if an agent proposed it), what, why, what it replaces. Benchmark numbers and links live in `BENCHMARKS.md`.

## Open decisions (lead)
1. Rupam's area: data and evals is the likely fit, to be settled with Rupam.
