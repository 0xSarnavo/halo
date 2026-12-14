"""Download Inkling-2-Mini and the UltraChat sample to the halo-runs volume on a CPU container.

Run once per Modal workspace, before the first GPU job, so no GPU minute is spent downloading:

    modal run pipeline/modal_jobs/prefetch_inkling.py

Files land in the HF cache layout under /mnt/halo/hf, the HF_HOME the GPU jobs use.
"""
import modal

app = modal.App("halo-prefetch-inkling")

image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_transfer]>=0.30", "datasets>=3.0")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

HF_HOME = "/mnt/halo/hf"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"  # the snapshot serve_inkling_mini.py serves (offline, pinned)


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=90 * 60,
)
def prefetch() -> None:
    import os
    import time

    os.environ["HF_HOME"] = HF_HOME
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import snapshot_download

    started = time.time()
    path = snapshot_download("thinkingmachines/Inkling-2-Mini", revision=REVISION, cache_dir=f"{HF_HOME}/hub")
    print(f"model at {path} after {time.time() - started:.0f} s")

    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", cache_dir=f"{HF_HOME}/datasets")
    print(f"ultrachat rows: {len(ds)} after {time.time() - started:.0f} s")
    volume.commit()


@app.local_entrypoint()
def main() -> None:
    prefetch.remote()
    print("prefetch done")
