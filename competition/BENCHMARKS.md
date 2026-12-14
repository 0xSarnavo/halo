# Benchmarks and model facts (team copy)

> Shared copy of the lead's model research. Facts with links, no plan. Update here first when a number changes, and add a row to `DECISIONS.md` if it changes a decision.


Collected Dec 4, 2026 from each model's HuggingFace card, `halo-private/agent-docs/models/`, and the ccore model and dataset cards. Vendor numbers: each card picks its own tests and settings, so compare across cards loosely. Facts only, not the plan.

## Benchmarks

**From the Inkling 2 Mini card** (the only table that runs these models on the same tests):

| | Inkling 2 Mini | Gemma 4 31B | Muse Glimmer 30B | Qwen3.8-27B |
|---|---|---|---|---|
| Weights used per token / total | 5.4B / 26.4B (3.4B active, looped 3×) | 30.7B dense | 30B dense | 27B dense |
| AA Index v5 | **20.1** | 4.4 | 6.3 | **20.1** |
| SWE-bench Verified (coding) | **79.2%** | 46.1% | 76.0% | 77.8% |
| Vibe Code Bench (building apps) | **77.9%** | – | – | 64.9% |
| Terminal Bench 2.1 | 71.6% | 43.4% | 51.7% | **73.0%** |
| MCP Atlas (tool use) | **82.7%** | 54.2% | 75.5% | 77.3% |
| ComplexConstraints (following instructions) | 33.4% | 31.6% | **35.6%** | 30.1% |
| LongBench v2 | **66.9%** | 52.9% | 33.1% | 52.3% |
| HLE (hard knowledge) | 15.2% | 7.2% | 9.1% | **15.3%** |

**From the other cards** (their own tests, not comparable with the table above):

| Model | Knowledge | Math | Coding | Instructions | Tool use |
|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 (no thinking) | MMLU-Pro 69.6, GPQA 62.0 | AIME25 47.4 | LiveCodeBench v6 35.1 | IFEval 83.4 | BFCL-v3 61.9 |
| Gemma 4 26B-A4B (thinking on) | MMLU-Pro 82.6, GPQA Diamond 82.3 | AIME 2026 88.3 | LiveCodeBench v6 77.1 | | Tau2 68.2 |
| gpt-oss-20b | GPQA Diamond 58.6–67.1 by setting | | | IFStruct 92.0 (community) | |

Inkling 2 Mini's own warnings:
- weakest on factual recall;
- it sometimes gets stuck in long reasoning loops, especially when debugging code;
- setting reasoning effort to minimum does not fully turn reasoning off.

The judges' general check covers instruction following, general knowledge, math and tool use, so factual recall is its weak spot there.

## 3D benchmarks (checked Dec 4)

| Benchmark | How it scores | Inkling 2 Mini | Our other candidates | For scale |
|---|---|---|---|---|
| [threejseval](https://threejseval.com/ranking) | Blind human votes on three.js scenes built by coding agents, 16 prompts | **#42 of 51**, Elo 1297 ±86, $0.04 per scene, 705 battles | None listed | #1 Fable 5.2 2174; GPT-6 Luna 1337; Mistral Large 4 last at 987 |
| [Design Arena](https://www.designarena.ai/models/inkling-2-mini) (single-file HTML, no agent) | Blind user votes | **#36 overall** (HTML boards), 50% win rate; its best board is 3D Design (exact rank not shown) | 3D board, Nov 21 snapshot of 186: Muse Glimmer 30B #126 (1059), Ministral 3 8B #161, gpt-oss-120b #180 (868) | Inkling 2 Small #7–8 (1441–1445) |
| ccore's own test | Browser render check, 70 runs | 44/70 render, 57/70 finish the HTML | – | after their LoRA: 56–59/70 |
| [AA-3D](https://artificialanalysis.ai/evaluations/aa-3d) (agent builds a scene) | Blind panel votes | Not ranked yet | – | Inkling 2 Small #16 |
| [3JSBench](https://generalcontextlabs.com/research/threejs) | Automatic shape checks (detached, intersecting, see-through parts) | Not tested (Oct 8 snapshot, 10 models) | – | GPT-6 Astra 78.7%, older Inkling 1.7% |
| 3DCodeBench (Blender code) | Geometry metrics | Not tested | – | – |

What it shows:
- Inkling 2 Mini is a mid-to-low entry among the big frontier models on 3D, but it's by far the strongest small open model on these boards. On Design Arena, gpt-oss-120b (the 20b's bigger sibling) is near the bottom, and Muse Glimmer 30B sits at #126.
- Qwen3-4B, gpt-oss-20b and Gemma 4 26B-A4B have no 3D scores anywhere. Our same-prompt test is the only comparison.
- 3JSBench's failure list (intersecting, detached, see-through and flickering parts) is a ready checklist for our own shape checks.

## Prior art: Inkling + three.js already exists

`ccore/Inkling-2-Mini-3D-Coder` (Nov 29–30, 2026; 80k downloads, 189 likes; demo Space `hugging-apps/inkling-2-mini-3d-coder`):
- **What it is:** a LoRA (rank 16) trained on Tinker (not Halo), 7,137 conversations. Text in, one standalone three.js HTML scene out.
- **Base Inkling 2 Mini, 70 runs:** 57 complete HTML, 44 rendered, 12 hit the 64K-token cap. Scenes took 38k–185k tokens, reasoning included.
- **After epoch 5:** 70 complete HTML, 56 rendered (59 at epoch 4), no cap hits, 34.7% fewer tokens.
- **The author's earlier Qwen3.5-4B version:** LoRA on the 4B model distorted sizes and proportions, so they switched to full fine-tuning.

Its training data:
- `ccore/ThreeJS-3D-Scenes` v1 has 4,146 scenes made with MiniMax M3.1 Flash; v2 (`ccore/ThreeJS-3D-Scenes-v2`) has 3,445 and does not name its generator. Both are MIT. Since Dec 4 we convert them into `world.v1` plans and credit them (see `DECISIONS.md`).
- v2 (3,445 scenes) doesn't name the model that made it.
- Both are tagged MIT.

What it means for us:
- **Good news:** base Inkling already writes working three.js, and a LoRA improves it on exactly this model.
- **Risk:** "Inkling writes three.js scenes" is already public. Our entry has to be clearly different, and anything we reuse goes in `builds_on`. Our main differences:
  - props for the studio (named parts, metres, y = 0, facing +z, compiled to `.tsx`);
  - short outputs;
  - edit mode;
  - geometry-scored RL in Halo.
- **Output length on one card:** Halo's Inkling 2 Mini LoRA fits rows up to about 9.8k tokens on a 96 GB card (12.8k ran out of memory). Scene-length outputs (30k+ tokens) won't train on one card. Short props will.

## Inkling 2 Mini vs Inkling 2 Small (both count for `ft-inkling`)

| | Inkling 2 Mini | Inkling 2 Small |
|---|---|---|
| Size | 26.4B total, 3.4B active (5.4B with loops) | 594B total, 17B active |
| GPUs to train in Halo | **1** card with 96 GB+ (LoRA, weights as bf16, 52.8 GB) | **2× B300** at least (LoRA over frozen NVFP4 experts, EP ≥ 2; 182 GiB per GPU before step 1) |
| Recipes Halo ships | SFT LoRA, 1 GPU | Two RL recipes only (exam QA, attention or expert LoRA), 2 B300 training + 2 B300 serving. No SFT recipe |
| RL in Halo | Offline GRPO only (online sync refused) | Online RL validated (vLLM adapter sync) |
| Modal cost per hour (Dec 4 prices) | RTX PRO 6000 $3.39, H200 $4.99 | 2× B300 $17.98; with 2 serving GPUs $35.95 |
| $200 Modal buys | ≈ 40–59 h | ≈ 11 h training only, ≈ 5.5 h with serving |
| Serving for the judges | Fits one GPU | Needs ≥ 500 GB of GPU memory (2× B300 or 4× H200) |
| On OpenRouter ($/M tokens in, out) | 0.06, 0.24 | 0.15, 0.50 (also on Nebius, Baseten, Modal, Together) |

Benchmarks, each from its own card (same tests unless noted):

| | Mini | Small |
|---|---|---|
| AA Index v5 | 20.1 | 30.6 |
| Vibe Code Bench | 77.9% | 81.6% |
| SWEBench Pro (Hard) | 77.9% | 86.3% |
| DeepSWE | 48.2% | 72.1% |
| MCP Atlas Public (tool use) | 82.7% | 85.0% |
| HLE-Diamond | 15.2% | 28.7% |
| AA-Omniscience non-hallucination | 63.4% | 73.3% |
| ComplexConstraints (Mini v1.1, Small v1.0) | 33.4% | 44.5% |
| Design Arena 3D Design | #36 overall HTML, 3D rank not shown | 1441–1457, #7–8 of 186 |
| AA-3D | not ranked | 1021–1027, #16 |
| threejseval | #42 of 51, 1297 | not seen |

Small is clearly stronger, especially at 3D (top 10 on Design Arena) and at facts. But it costs 5–10× more per hour, and Halo has no SFT recipe for it. Small is open (Apache-2.0) and cheap through APIs, so it can also act as the **teacher** that writes training data for Mini: same family, same chat format, and allowed under our data rule.

## Halo fit, Inkling 2 Mini

- LoRA on one card, attention only at rank 16, as in Halo's tested recipe (`examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`). It loads as a 52.8 GB bf16 model.
- Not supported in Halo: PP, CP, TP and the MTP draft head. Online RL weight or adapter sync is refused for Mini, so RL means **offline GRPO**, which was the plan anyway.
- Serving: the HF card lists vLLM and SGLang. **To verify:** which vLLM the judges' rerun can use for Mini. Halo has a separate vLLM build for Inkling 2, and the rerun stays on the 1.3.0 vLLM image (a pinned `pip install` is allowed).
