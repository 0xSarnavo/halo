"""5-step Halo smoke test on one Modal H100.

Proves Halo 1.3.0 runs on Modal before any real training: pulls Halo's Hopper image,
runs the shipped Qwen3-4B LoRA SFT example for 5 steps, logs nowhere, pushes nothing.

    modal run pipeline/modal_jobs/smoke_test.py

Based on human-docs/modal.md ("SFT on one B200 with whitehalo"), switched to H100.
The first run pulls the ~45 GB image once; later runs start in seconds.
"""
from pathlib import Path

import modal

app = modal.App("halo-smoke-test")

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
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=45 * 60,  # hard stop so a stuck run can't eat credits
)
def smoke() -> int:
    import os
    import subprocess

    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
                         capture_output=True, text=True).stdout)
    os.chdir("/workspace")
    result = wh.sft(
        wh.example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        overrides=[
            wh.override("output_dir", "/mnt/halo/checkpoints/smoke-qwen3-4b-lora"),
            wh.override("report_to", "none"),
            wh.override("max_steps", 5),
        ],
    )
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main() -> None:
    rc = smoke.remote()
    print("smoke test exit code:", rc)
    if rc != 0:
        raise SystemExit(rc)
