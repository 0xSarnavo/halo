# Dec 9 blocks-only run

The Dec 9 run trained Inkling-2-Mini on 316 blocks-only examples using rank-16 LoRA on one H200 with Halo 1.3.0. The experiment used two legacy datasets containing 199 Claude Opus 5.5 examples and 117 TRELLIS examples. The blocks-only scope excluded the newer Mistral/Codex cohort, Muse, and other makers. The team's Dec 8 decision keeps TRELLIS comparison-only, so the Dec 9 checkpoints are for historical analysis.

The training config and seed-0 eval command both left `reasoning_effort` unset. The pinned Mini chat template defaults to 0.9 (high). Every training example had an assistant `reasoning_content` field. In 312 examples it contained a short `Parts:` outline, and in four it was empty.

Checkpoint 114 averaged **19.0 commands** over valid outputs in the 300-prompt seed-0 evaluation. Base averaged 19.1, and checkpoint 57 averaged 17.8.

Both checkpoints' item outputs and summaries are in the [private Hugging Face dataset](https://huggingface.co/datasets/halo-private/dec9-blocks-eval/tree/24909fe2985fa8d0e5d4d5c15d44e829c3435f20).

## Serving the checkpoints

The converter keeps the original LoRA matrices and moves their keys from Halo's attention module names to the Mini release names. vLLM packs the query, key, value, and relative-position projections into `qkvr` and loads the output projection into `wo_ud`. The adapter runs over the original quantized Mini weights. Convert each checkpoint with `python -m pipeline.serving.convert_inkling_mini_adapter INPUT OUTPUT`, or use `pipeline/modal_jobs/item_jobs.py::convert_mini_adapter` for files on the Modal volume. The seed-0 eval served both rank-16 adapters on one H100 with `halo:vllm-0.34.0rc1.dev1133`.

The historical [data builder](../pipeline/legacy_blocks/build_data.py) pins the three source exports, and [the SFT config](../pipeline/legacy_blocks/sft-legacy-blocks.yaml) records the training settings. The training dataset's 100-row test split was sampled from training rows. The [checkpoint eval](../pipeline/modal_jobs/eval_legacy_blocks.py) uses the separate held-out prompt suite.

The original [training run](https://modal.com/apps/trixxy2004/main/ap-odEQt0sTugbeovNuLrt5V8) and [evaluation run](https://modal.com/apps/trixxy2004/main/ap-o3Cb1nW7fergbDv6L6IeOO) require Modal workspace access.
