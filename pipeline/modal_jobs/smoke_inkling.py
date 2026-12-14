"""5-step Halo smoke test for Inkling-2-Mini LoRA on one Modal H200.

Proves Halo's one-GPU Inkling-2-Mini recipe runs on Modal before any real training: pulls Halo's
Hopper image, runs the shipped LoRA SFT example for 5 steps, logs nowhere, pushes nothing, and
prints peak GPU memory. The recipe was measured by Halo on an H200 (rows of 8,192 packed tokens,
peak about 84 GiB), so the 141 GB card has room.

    modal run pipeline/modal_jobs/smoke_inkling.py

Based on human-docs/modal.md and examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml.
The first run pulls the ~45 GB image and the 52.8 GB model once; later runs start faster.
"""
from pathlib import Path

import modal

app = modal.App("halo-smoke-inkling")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=60 * 60,  # hard stop so a stuck run can't eat credits
)
def smoke() -> int:
    import os
    import subprocess
    import time

    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
                         capture_output=True, text=True).stdout)
    os.chdir("/workspace")
    started = time.time()
    result = wh.sft(
        wh.example("examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"),
        overrides=[
            wh.override("output_dir", "/mnt/halo/checkpoints/smoke-inkling2-mini-lora"),
            wh.override("report_to", "none"),
            wh.override("max_steps", 5),
            wh.override("eval_strategy", "no"),
            wh.override("dataset_num_proc", 8),
        ],
    )
    print(f"wall time: {time.time() - started:.0f} s (includes model download on a cold volume)")
    log = Path("/mnt/halo/checkpoints/smoke-inkling2-mini-lora/log/run.log")
    if log.exists():
        lines = log.read_text().splitlines()
        print("\n".join(line for line in lines if "GiB" in line or "loss" in line.lower())[-4000:])
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main() -> None:
    rc = smoke.remote()
    print("smoke test exit code:", rc)
    if rc != 0:
        raise SystemExit(rc)
