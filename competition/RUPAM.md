# Start here, Rupam

Team file. Dec 7, 2026. What you need to run the item-data scripts and do your part of the training-data plan.

Read in this order: `AGENTS.md` (competition rules), `competition/PLAN.md`, `competition/DECISIONS.md`, then `competition/training-plan/PLAN.md` and `competition/training-plan/steps/00-setup.md`.

## Your job

Steps 3 to 6 of the runbook in `competition/training-plan/steps/`:

| Step | What |
|---|---|
| `03-master-table.md` | One table (`master.jsonl`) of every item we hold |
| `04-new-prompts-items.md` | New generator prompts and CSV-noun prompts, makers, blind picks |
| `05-select-clean-split.md` | Selection rules, the strict held-out scan, caps, seeds |
| `06-training-files.md` | The exact Halo training files |

The scripts these steps need do not exist yet. Each one is specified in `competition/training-plan/scripts-to-write.md` (S1 to S8, S12): Python under `worlds/data/`, tests under `worlds/tests/`. Each step ends with a gate: report to the lead and wait for "go".

## Rules

- **Every row names its maker, Claude models included** (lead's decision Dec 8, `competition/DECISIONS.md`): the probe's Claude rows (opus/sonnet/haiku) train with `teacher_model` naming the exact model, and the dataset card / `generated_with` list them; only TRELLIS/gen3d stays `comparison_only`. Agents still write code, filters and docs — never row content. Prompts come from our generator code or a named model. A bad row is dropped or made again by its maker. Public datasets on the scrape "allowed" list (MIT/Apache/CC-BY) may be converted by code with `source`+`license` per row, ext rows capped at 20% of train.
- **Opus only picks.** Its 1 to 5 score chooses and filters. Its words (`problems`, `looks_like`) are stripped from every file you build, and its score is never a pair label or a reward.
- **Held-out nouns never reach training.** The 60 nouns in `HELD_OUT_SIBLINGS` (`worlds/gen/item_prompts.py`) and their near names are scanned in every text field. A hit drops the row. Never edit `item_prompts.py`: the eval reads it.
- **Every row names its maker**: provider, exact model id, route (`teacher`).
- **No secrets** in any file, commit, command line or log. Keys live in `.env` (git-ignored). Never print it.
- **A `DECISIONS.md` row for every change** to the plan, model, data rules, eval or schedule, in the same commit, with who (you, and the agent and model). The lead signs and pushes.
- Nothing trains on a laptop: GPU work runs on Modal. Each of us uses our own Modal workspace with spend limit $0 (`competition/SETUP.md`).

## Setup

1. Clone the private copy and take the lead's branch (`AGENTS.md`, "Check the setup", teammate case):
   ```bash
   git clone https://github.com/0xSarnavo/halo-private.git && cd halo-private
   git remote add halo https://github.com/whitecircle/halo.git
   git checkout work
   ```
2. Install [uv](https://docs.astral.sh/uv/). Everything runs through it, from the repo root, with Python 3.12. Check:
   ```bash
   uv run -q --no-project --python 3.12 --with numpy --with pytest --with pillow python -m pytest -q worlds/tests
   ```
3. Make `.env` at the repo root (start from `.env.example`). Names only here; ask the lead which ones you get, or make your own:
   - `HF_TOKEN`: your own token, to download the private datasets from the `halo-private` org.
   - `MISTRAL_API_KEY`: Mistral Large 4 (maker, API fallback; CSV nouns, S5).
   - `META_API_KEY`: Muse Spark 1.3 (third maker).
   - `MODAL_INKLING_URL`, `MODAL_INKLING_KEY`: the Inkling 2 Mini endpoint (replay rows in step 06, Mini runs). Either the lead's endpoint or your own deploy of `pipeline/modal_jobs/serve_inkling_mini.py` (it needs the Modal secret `inkling-mini-key` and the weights on your `halo-runs` volume, put there by `pipeline/modal_jobs/prefetch_inkling.py`).
   - Optional: `OPENROUTER_API_KEY`, `NEBIUS_API_KEY` (other makers).
4. Pick a data folder outside the repo and pull the datasets into it. The scripts read `ITEMS_DATA` (default: `runs/` beside the repo):
   ```bash
   export ITEMS_DATA=$HOME/halo-items          # put this in your shell profile
   hf auth login                               # or export HF_TOKEN from .env
   dl() { uvx --from huggingface_hub hf download "$1" --repo-type dataset --local-dir "$ITEMS_DATA/$2"; }
   dl halo-private/item-probe       item-probe
   dl halo-private/item-csv-rebuild csv-rebuild
   dl halo-private/item-mini-sol    csv-mini2
   dl halo-private/item-trellis-csv csv-rebuild/gen3d-trellis
   mv "$ITEMS_DATA/csv-mini2/first-loop" "$ITEMS_DATA/csv-mini"   # the first Mini loop lives in its own folder
   ```
   `huggingface-cli download` is the old name of `hf download` and no longer works in current `huggingface_hub`. The datasets are private in the team org `halo-private` on HuggingFace (https://huggingface.co/halo-private): accept the lead's invite to the org first, then make your own HF token with read access (never use someone else's).

## The scripts (`pipeline/`)

Run every Python script as a module from the repo root, for example `uv run -q --no-project --python 3.12 --with numpy python -m pipeline.csv_rebuild.pick_and_pairs --help`. Shell scripts: `bash` or `zsh` as their first line says, from the repo root. Each file's docstring or header has its full command. `pipeline/paths.py` and `pipeline/env.sh` hold the one rule for finding the repo and `ITEMS_DATA`.

| Folder | Script | What it does |
|---|---|---|
| `csv_rebuild/` | `recheck_prompts.py` | Re-checks the cleaned CSV prompts (held-out nouns, repeats) and splits them into waves |
| | `run_maker.py` | `worlds.gen.item_teach` plus a Mistral API spend cap and call counts per row |
| | `mistral_batch.py` | First tries through Mistral's batch API (half price) |
| | `judge_candidates.py` | Blind judge: all candidates of a prompt as pictures in one call, scores 1 to 5 (Claude Opus or GPT-6 via Codex) |
| | `prerender.py` | Draws the judge's render sheets ahead of it |
| | `pick_and_pairs.py` | Picks the best candidate per prompt; writes `final`, `groups` (GRPO), `pairs`; refuses any Claude-made or Claude-revised row |
| | `fix_prompts.py` | Fix pass: a non-Claude critic names problems, the item's own maker revises once |
| | `gates.py`, `review_page.py` | Gate numbers per wave, and a local review page |
| | `full_run.sh`, `run_wave.sh`, `fill_2000.sh`, `judge_new.sh`, `luna_rescue.sh` | How the CSV rebuild was driven, stage by stage (restartable) |
| `mini/` | `phases.py` | Inkling Mini: GPT-6 Sol reviews the best of two one-shots, Mini rebuilds once |
| | `run_all.sh`, `retry_failed.sh`, `rebuild_bursts.sh` | Drive the three phases; failed tries are kept |
| | `checkin.py`, `cost_watch.py` | Progress report; pause the Modal work at a spend limit |
| `ops/` | `status.py` | Live progress of every data job |
| | `fail_report.py` | First-try failures per maker, by checker code |
| | `codex_watch.py`, `modal_cost_alerts.py` | Codex usage meters; Modal spend alerts every $5 |
| | `hf_upload.py` | Uploads the data to the private HF datasets (lead only) |
| `gallery/` | `build.py`, `thumbs.py`, `index.html`, `autobuild.sh` | The local item gallery in `$ITEMS_DATA/gallery` |
| `modal_jobs/` | `serve_inkling_mini.py` | Inkling 2 Mini as a private vLLM endpoint |
| | `eval_items.py`, `eval_inkling.py` | The item eval and the old world eval on one H200 (transformers) |
| | `prefetch_inkling.py`, `smoke_inkling.py`, `smoke_test.py` | Weights onto the volume; 5-step Halo smoke tests |
| | `gallery_thumbs.py` | Gallery pictures drawn on Modal CPUs |
| | `gen3d/` | TRELLIS text-to-3D comparison (comparison only) |

## What is not portable

- **Subscriptions.** The judge (`--provider claude`), GPT-6 Sol and Luna (`--provider codex`) and Mistral Vibe (`--provider vibe`) call the `claude`, `codex` and `vibe` CLIs, logged in to a subscription. Without your own logins those providers fail; use the API makers (`mistral`, `meta`, `openrouter`, `nebius`) and ask the lead to run the Opus judging. Daily caps and usage live in `~/.cache/worlds/subs-ledger.jsonl` on each machine.
- **Modal.** The jobs use the volume `halo-runs` and the secrets `huggingface-secret` and `inkling-mini-key` in whichever workspace you are logged in to. Make them in yours, or ask the lead to run the job.
- **The Mini endpoint** in `.env` is whoever deployed it. `cost_watch.py`, `modal_cost_alerts.py` and `status.py` read the logged-in workspace's bill.
- **macOS only:** `gallery/autobuild.sh` (BSD `stat`). The `zsh` scripts need `zsh` installed on Linux.
- **The gallery's old-CSV tab** needs the lead's CSV file (`ITEMS_CSV`); without it the tab is empty.
- **The lead's private notes** (`SUBMIT-CHECKLIST.md`, `STATUS.md`, `CREDITS.md`) are not in the repo. Ask when a step points to one.

## Serving Inkling 2 Mini from your Modal account

Your Modal workspace runs the team's main Mini endpoint. The maker's `--provider inkling` tries it first (`modal-inkling`), then the backups in `INKLING_BACKENDS` (Baseten, a HuggingFace endpoint), and writes the one that answered into each row's `teacher.backend`. The server is `pipeline/modal_jobs/serve_inkling_mini.py`: vLLM in Halo's `vllm-0.34.0rc1.dev1133` image, one H100 (about $4.29 an hour while a copy runs), off after 5 idle minutes.

1. Log in to your own workspace: `uv tool install modal`, then `modal setup`. Check `modal profile current` names your workspace, not the lead's.
2. Make two secrets in the Modal dashboard (Secrets, New secret, Custom), so no value lands in your shell history:
   - `huggingface-secret` with `HF_TOKEN` = your own HF read token. The model is public; the prefetch job only needs the secret to exist.
   - `inkling-mini-key` with `VLLM_API_KEY` = a new random key. Make it into a file only you can read, then paste it into the dashboard:
     ```bash
     umask 077 && python3 -c "import secrets; print(secrets.token_urlsafe(32))" > ~/.inkling-mini-key
     ```
     The server refuses to start without this key, and every `/v1` call needs it as `Authorization: Bearer <key>`.
3. Put the weights on your volume (CPU only, about 3 minutes, a few cents). It makes the volume `halo-runs` and downloads the pinned snapshot `fcd43a42` the server reads offline:
   ```bash
   modal run pipeline/modal_jobs/prefetch_inkling.py
   ```
4. Check the GPU and the vLLM build (one H100 for about 2 minutes), then deploy:
   ```bash
   modal run pipeline/modal_jobs/serve_inkling_mini.py::check
   modal deploy pipeline/modal_jobs/serve_inkling_mini.py
   ```
   The deploy prints the URL, `https://<workspace>--halo-inkling-mini-serve.modal.run`. The first call after an idle spell waits for a cold start (image, weights, compile): give it up to 25 minutes the first time.
5. Test it with the key read from the file, not typed:
   ```bash
   curl -s "$URL/v1/models" -H "Authorization: Bearer $(cat ~/.inkling-mini-key)"
   ```
6. Send the lead the URL and key encrypted to the lead's GPG key, never as plain text in chat, an issue, a commit or a log. The `.asc` file is safe to send in chat:
   ```bash
   curl -s https://github.com/0xSarnavo.gpg -o lead.gpg
   gpg --show-keys lead.gpg && gpg --import lead.gpg   # note the fingerprint it shows
   printf 'MODAL_INKLING_URL=%s\nMODAL_INKLING_KEY=%s\n' "$URL" "$(cat ~/.inkling-mini-key)" \
     | gpg --encrypt --armor --recipient <fingerprint> > inkling-endpoint.asc
   ```
7. Stop it when a batch ends: `modal app stop halo-inkling-mini`. A busy copy does not stop by itself. More copies for a big batch: `INKLING_MAX_CONTAINERS=3 modal deploy pipeline/modal_jobs/serve_inkling_mini.py`. A new key: change the secret, then deploy again, and send the new key the same way.

**The lead's side.** `gpg --decrypt inkling-endpoint.asc`, then replace the two lines `MODAL_INKLING_URL` and `MODAL_INKLING_KEY` in the repo's `.env` by hand. Replace, don't append: `read_env_file` keeps the first value it reads. Check with one prompt: `uv run -q --no-project --python 3.12 --with numpy --with pillow python -m worlds.gen.item_teach --seed 1 --n 1 --out /tmp/mini-check --provider inkling --critiques 0 --env-file .env`, and look for `"backend": "modal-inkling"` in its row.
