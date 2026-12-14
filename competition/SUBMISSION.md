# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: none
- Team lead: @0xSarnavo
- Branch of the public fork that holds the final code: work

## What changed and why

We fine-tuned Inkling-2-Mini with Halo so that a short prompt becomes one 3D item made of blocks. The model writes a short list of shape commands, and plain Python turns it into blocks. The base model often breaks the format with one wrong number, which spoils the whole item. We trained a rank-16 attention LoRA on 1,503 checked items made by several models and scored 4 or 5 out of 5 by AI judges. The training rows are rebuilt by `pipeline/legacy_blocks/build_run_a.py`, the format and checker in `worlds/items`, and the eval in `worlds/eval`. Halo's own code is unchanged.

## Result

Share of valid items on held-out prompts, 300 prompts on each of three eval seeds, one H100, `reasoning_effort` none for both models, temperature 0.7, 15,000-token cap:

| | Base | Ours |
|---|---|---|
| Seed 1 | 0.81 | 0.91 |
| Seed 2 | 0.85 | 0.92 |
| Seed 3 | 0.9033 | 0.9233 |
| **All** | **0.8544** | **0.9178** |
| Structure composite, all seeds | 0.7883 | 0.8382 |
| Mean output tokens | 3,749.6 | 3,453.9 |
| Answers at the token cap | 0 | 1 |
| Blind picture test, wins out of 100 (12 ties) | 44 | 44 |

## How to reproduce

Inside Halo's vLLM image (`halo:vllm-0.34.0rc1.dev1133`), on one H100, about 9 minutes per model and seed:

```bash
python -m worlds.eval.launch_item_eval --model base --seed 1 --out /tmp/items/base
python -m worlds.eval.launch_item_eval --model Sarnavo/inkling-blocks-lora --seed 1 --out /tmp/items/ours
```

Run seeds 1, 2 and 3 for the full result.

Training, on one H200 with Halo 1.3.0:

```bash
python scripts/training/sft.py pipeline/legacy_blocks/sft-run-a.yaml --report_to=none
```

## What it builds on

The base model is `thinkingmachines/Inkling-2-Mini`. Training and serving use Halo. The models that made the training items are listed in `finetune.generated_with`.

## Limits

- The score checks structure. In a blind picture test the items did not look better than the base model's.
- The 900 runs cover 524 distinct prompt and grid pairs.
- Seed 1 prompts were used earlier, with the base model, to choose the token cap.
- Both training runs used the same seed, and general skills were not measured.
- Adding 78 TRELLIS items made the model worse, so we dropped them.
- We missed the cutoff. A first run was trained and tested before it. The released checkpoint is a retrain with the same data, settings and seed, finished on Dec 15.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @0xSarnavo, 2026-12-04
- Rules read and accepted by: @rupam-04, 2026-12-08
