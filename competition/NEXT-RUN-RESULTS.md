# Next-run results

The Dec 13 reasoning sweep scored the same 100 seed-0 held-out prompts on Inkling-2-Mini base and checkpoint 114. Both used the approved Inkling vLLM image on one Modal H100 each in Rupam's workspace, with temperature 0.7 and a 15,000-token cap. The four-prompt probe produced distinct completion-token counts for each setting on both models.

| Effort | Base valid | Base composite | Base mean tokens | Base cap hits | Checkpoint 114 valid | Checkpoint 114 composite | Checkpoint 114 mean tokens | Checkpoint 114 cap hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 91/100 | 0.8397 | 3,947.7 | 0 | 87/100 | 0.8221 | 5,150.2 | 3 |
| low | 77/100 | 0.7192 | 2,124.2 | 0 | 87/100 | 0.8152 | 2 |
| medium | 81/100 | 0.7571 | 4,459.3 | 0 | 90/100 | 0.8479 | 0 |
| high | 70/100 | 0.6514 | 7,913.1 | 6 | 81/100 | 0.7668 | 16 |

Run A uses `none` for training and for both models in evaluation. It had the highest mean composite and valid rate across the two models in this sweep. Checkpoint 114 is the historical TRELLIS experiment and was used only to choose the effort.

The logs and raw outputs are on Rupam's Modal workspace. [Base sweep](https://modal.com/apps/trixxy2004/main/ap-gzCcj96wIzEEETA7utftGS) · [Checkpoint 114 sweep](https://modal.com/apps/trixxy2004/main/ap-EcITZYtdIMWLWjo6c3OjQp)

## Run A training

Run A trained on 1,503 rows from the audited short-CSV selection. The SFT run used Halo 1.3.0 and rank-16 attention LoRA on one H200. It completed two epochs and 472 optimizer steps in 2,805 seconds of trainer time. The final adapter converted to 240 vLLM tensors at rank 16. [SFT config](../pipeline/legacy_blocks/sft-run-a.yaml) · [Training log](https://modal.com/apps/trixxy2004/main/ap-urqQqwsulQAJovP2cjzj63) · [Adapter conversion](https://modal.com/apps/trixxy2004/main/ap-dAWYQKhTLAmVikY9tkKwJX)

## Seed 0 check

Both models stayed below the cap on all 50 matched prompts. Run A advanced to the final evaluation on seeds 1–3. [Seed 0 log](https://modal.com/apps/trixxy2004/main/ap-LF9U3noN6zTKWzNGI7gQKk)

| Model | Valid | Composite | Mean tokens | Cap hits |
|---|---:|---:|---:|---:|
| Base | 44/50 | 0.8284 | 3,938.4 | 0 |
| Run A | 49/50 | 0.8969 | 4,358.5 | 0 |

## Final evaluation

The base model and Run A checkpoint 472 used `none` on 300 matched held-out prompts per seed, with the same vLLM image, temperature and cap as the tuning sweep. The 900 paired prompt instances contain 524 distinct text-and-grid pairs. The composite uses the item checker and voxel structure scores. [Final evaluation log](https://modal.com/apps/trixxy2004/main/ap-2t2MXX9FXWjFFkBOWSW9Be)

| Seed | Base valid | Run A valid | Base composite | Run A composite | Base mean tokens | Run A mean tokens | Base cap hits | Run A cap hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 256/300 | 283/300 | 0.7944 | 0.8655 | 3,697.6 | 3,752.2 | 0 | 1 |
| 2 | 255/300 | 275/300 | 0.7837 | 0.8420 | 3,803.3 | 3,987.1 | 0 | 3 |
| 3 | 255/300 | 276/300 | 0.7849 | 0.8464 | 3,681.1 | 3,905.9 | 0 | 0 |
| All | 766/900 | 834/900 | 0.7877 | 0.8513 | 3,727.3 | 3,881.7 | 0 | 4 |

Run A produced 68 more valid outputs and gained 0.0636 composite. The 95% paired bootstrap interval was [0.0353, 0.0923] when resampling by text and grid. Mean output length rose 4.1%, and four Run A outputs reached the cap.

## Run B data

Run B keeps all 1,503 Run A training rows and adds 78 short TRELLIS items, for 1,581 rows total. The combined dataset had zero exact matches and zero held-out term hits against 3,000 evaluation prompts. Replaying the finalizer with the pinned original voxel files and Luna verdicts reproduced the qualifying export byte for byte. All 78 passed the item checker, had at most 60 commands, achieved shape IoU of at least 0.900878, and matched the original colour on every overlapping voxel.

The TRELLIS replies use the shortened commands and an empty assistant reasoning field. Their longest rendered chat was 3,427 tokens, and their longest answer was 2,166 tokens. The Run A rows and placeholder test split match the original files byte for byte. Both runs use `reasoning_effort=none` and the same training settings. [Pinned TRELLIS data and judge scores](https://huggingface.co/datasets/halo-private/item-trellis-short-run-b/tree/8faa5c4804c16e708a7a7a35ba19706a331664b1) · [Run B builder](../pipeline/build_run_b.py)

## Run B training and seed 0 comparison

Run B trained for two epochs and 508 optimizer steps on one H200 in Rupam's Modal workspace. Trainer time was 2,992 seconds. The final checkpoint converted to 240 rank-16 vLLM tensors. [Training log](https://modal.com/apps/trixxy2004/main/ap-C7Z3ayeuuleKb9AwzhVFaw)

Base, Run A checkpoint 472 and Run B checkpoint 508 were scored on the same 50 seed-0 prompts, using `none` on one H100. [Matched evaluation log](https://modal.com/apps/trixxy2004/main/ap-G8ZXKYvTTKDW2ixu5rbFbQ)

| Model | Valid | Composite | Mean tokens | Median tokens | Cap hits |
|---|---:|---:|---:|---:|---:|
| Base | 44/50 | 0.8109 | 4,002.4 | 3,560.5 | 0 |
| Run A | 45/50 | 0.8123 | 3,752.3 | 3,475 | 0 |
| Run B | 33/50 | 0.5588 | 2,329.0 | 925 | 3 |

Run B's composite fell 0.2536 below Run A's, with a 95% paired bootstrap interval of [−0.3872, −0.1241]. Of B's 17 invalid outputs, eight went out of grid, four failed parsing, two had floating parts, two exceeded the command limit, and one used a bad number. Three of the four parse failures reached the token cap.

The team retains Run A based on the matched seed-0 comparison. Its completed seeds 1–3 evaluation above supplies the final held-out numbers.

## Release retrain, Dec 15

The Run A checkpoint 472 file was not available to the lead, so Run A was trained again on the lead's Modal workspace from the rebuilt 1,503 rows, with the same config and seed. It completed 472 steps in 2,770 seconds of trainer time and converted to 240 rank-16 tensors. Base and the retrain were then scored in one job on seeds 1 to 3 with the settings of the final evaluation above. The summaries are in [`evals/`](evals).

| Seed | Base valid | Retrain valid | Base composite | Retrain composite |
|---|---:|---:|---:|---:|
| 1 | 243/300 | 273/300 | 0.7467 | 0.8343 |
| 2 | 255/300 | 276/300 | 0.7793 | 0.8399 |
| 3 | 271/300 | 277/300 | 0.8388 | 0.8403 |
| All | 769/900 | 826/900 | 0.7883 | 0.8382 |

The valid share rose by 0.0633, 95% interval [0.0342, 0.0934], and the composite by 0.0499, [0.0221, 0.0782], from a paired bootstrap that resamples the 524 text-and-grid pairs. A run of `worlds.eval.launch_item_eval` from a clean copy on seed 1 gave 268 valid for the retrain and 248 for base. In a blind picture test of 100 pairs where both items were valid, Claude Fable picked each model 44 times, with 12 ties.
