# Setup, monitoring and spend safety (team)

Dec 4, 2026. For everyone who runs jobs for this entry. Each person uses **their own Modal workspace and their own credits** (decision of Dec 4). The same steps apply to each. Read `AGENTS.md` and `PLAN.md` first.

## The three rules that keep cards safe
1. **Spend limit $0 on Modal.** Modal has two caps. The *budget* caps usage before credits. The *spend limit* caps what leaves your card after credits. Set the spend limit to **$0**: Modal then stops any workload that would cost out-of-pocket money, while credit-covered work keeps running ([Modal budgets](https://modal.com/docs/guide/budgets)). Set the budget (Modal calls it the usage limit) to **$225** as a second fence under the credit: the $200 claim plus the Starter plan's $30 a month showed as $230 on Dec 4.
2. **Every job has a timeout and runs attached.** `modal run` stops the app when you press Ctrl-C or the terminal closes. Never `modal deploy` for training, never a Space or server left on. Every function sets `timeout=` (the smoke test: 60 min).
3. **Look before and after every GPU job.** `modal billing summary` before, `modal app list` during, `modal billing summary` after. Write the cost in `DECISIONS.md` only if it changes the plan; otherwise in your own notes.

## One-time setup (about 20 minutes)

### Modal
1. Account at modal.com, note the workspace name (top left of modal.com/apps; case-sensitive).
2. Settings → Usage & Billing: add a card (required for GPUs even with credits), then set **Budget $225** and **Spend limit $0**. Screenshot both.
3. Redeem the credit through the Notion "Modal / Credit claim" form with your Luma email and workspace name. Credits arrive in batches, sometimes once a day. Check the Credits card on the billing page.
4. `pip install modal` (or `uv tool install modal`), then `modal setup` in a terminal. It opens the browser and writes `~/.modal.toml`.
5. `modal billing rates | grep -i h200` to see the live price. Our estimate is about $5/h.

### HuggingFace
1. Account with the **Luma email**. Settings → Access Tokens → New token, type **Write**, name it `halo-modal`.
2. Put it in Modal as a secret, typed in your own terminal, never pasted into a chat:
   `modal secret create huggingface-secret HF_TOKEN=hf_...`
3. Do **not** add a card to HF. Uploads and CPU Spaces are free. GPU Spaces run until stopped, so set a sleep timer if one is ever made.
4. Credits (150) are optional. If they haven't arrived: billing page, spam folder for a coupon link, then the HF claim form, then `#support-huggingface` once.

### Other credits (card risks)
| Service | Risk | Guard |
|---|---|---|
| Mistral | Pay-as-you-go can charge the card past the $100 gift | Turn it on only on the day batch teacher jobs run, set a monthly spending limit in Admin → Billing first, turn it off after |
| Nebius, OpenRouter, White Circle | Prepaid, stop at zero | None needed |
| Meta | Needs a card on file | Not used for training; only add it if we actually use it |
| Baseten | Unverified accounts are rate-limited, not charged | Verify when the credit arrives |

## Before the first GPU minute: prefetch on CPU
The Inkling-2-Mini weights are 53 GB. Downloading them inside a GPU container costs GPU time. `modal run modal/prefetch_inkling.py` downloads the model (and the UltraChat sample) to the `halo-runs` volume on a CPU container for cents. Run it once per workspace. The GPU jobs then find the files in `HF_HOME`.

## The smoke test
`modal run modal/smoke_inkling.py`: Halo's own Inkling-2-Mini LoRA recipe, 5 steps, one H200, logs nowhere, uploads nothing. Expected: 15–30 minutes, about $2–3, exit code 0, peak memory printed. It proves the image, the model load, the kernel warm-up and the trainer. Run it before any real training, and again after any image change.

## Monitoring (open a second terminal)
| What | Command |
|---|---|
| Running apps and their age | `modal app list` |
| Live logs | `modal app logs <app-id>` |
| Running containers | `modal container list` |
| Stop one app now | `modal app stop <app-id>` |
| Stop one container now | `modal container stop <container-id>` |
| Spend so far this cycle | `modal billing summary` |
| What's on the volume (checkpoints, caches) | `modal volume ls halo-runs /checkpoints` |
| Dashboard | `modal dashboard` |
Rule of thumb: a job that shows no new log line for 10 minutes gets stopped and investigated, not waited on.

## Cost plan (estimates, H200 at about $5/h)
| Job | Time | Cost |
|---|---|---|
| Prefetch (CPU) | 10 min (measured Dec 4: 2 min 47 s) | < $0.10 (measured: $0.04) |
| Smoke test | 15–30 min (measured Dec 4: 15 min, first image pull included) | $2–3 (measured: about $1) |
| Baseline eval, base model, 3 seeds | 1–1.5 h | $5–8 |
| SFT run | 2–4 h | $10–20 |
| Sampling 8 × 1,000 prompts | 1–2 h | $5–10 |
| Offline GRPO round | 2–3 h | $10–15 |
| Full eval, both models, 3 seeds | 2–3 h | $10–15 |
| Clean-checkout rerun | 1 h | $5 |
| **Total for one full pass** | | **$50–80** |
That leaves room for one failed run of each kind inside $200. A second GRPO round or a second SFT run is affordable; a third is not without the second workspace.

## Volume hygiene
Checkpoints go to `/mnt/halo/checkpoints/<run-name>`. Delete failed runs' folders (`modal volume rm halo-runs /checkpoints/<name> -r`). Storage is cheap but not free; keep the volume under 200 GB. Never store a token on the volume.

## What never happens
- No `modal deploy`, no always-on server, no GPU Space left running.
- No job without `timeout=`.
- No token in a file in this repo, in a Modal image layer or in a chat.
- No training on a laptop, no `pip install halo` (it is `whitehalo==1.3.0`).
- No multi-GPU job unless `DECISIONS.md` has a row saying why.

## Stuck? In this order
1. `modal app logs <id>` for the last error; Halo's `<output_dir>/log/run.log` on the volume.
2. `halo-private/agent-docs/reference/troubleshooting.md`.
3. `#support-modal` on Discord, or a Halo issue with the Competition box ticked (commit, GPU, command, config, run.log).
