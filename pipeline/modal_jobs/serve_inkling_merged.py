"""Serve a merged Inkling checkpoint as a private OpenAI-compatible Modal endpoint.

The maker script calls it as provider `modal-inkling` (worlds/gen/teach.py), with MODAL_INKLING_URL and
MODAL_INKLING_KEY from the repo's .env. Run from the repo root.

    INKLING_MERGED_DIR=/mnt/halo/checkpoints/t5-merged modal run pipeline/modal_jobs/serve_inkling_merged.py::check
    INKLING_MERGED_DIR=/mnt/halo/checkpoints/t5-merged modal deploy pipeline/modal_jobs/serve_inkling_merged.py
The merged checkpoint must already exist under /mnt/halo/checkpoints/ on the halo-runs volume.
The inkling-mini-key secret supplies VLLM_API_KEY for the private vLLM endpoint.
"""
import os
import subprocess

import modal

APP_NAME = "halo-inkling-merged"
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133"
MODEL = os.environ.get("INKLING_MERGED_DIR", "")
if not MODEL.startswith("/mnt/halo/checkpoints/"):
    raise ValueError("INKLING_MERGED_DIR must be under /mnt/halo/checkpoints/")
SERVED_NAMES = [MODEL, "item"]
GPU = os.environ.get("INKLING_GPU", "H100")
IDLE_MINUTES = 5
MAX_MODEL_LEN = 49152  # a repair round resends the first reply: ~20k in plus up to 16k out
MAX_INPUTS = 128  # requests one container takes at once (the client decides how many are open); vLLM batches them
# GPU copies. With more than one, Modal starts another copy when the open calls per copy pass TARGET_INPUTS
# (48 ran on one H100 with nothing waiting and the KV cache at most 65% full) and routes no call to a copy
# until its port answers.
MAX_CONTAINERS = int(os.environ.get("INKLING_MAX_CONTAINERS", "1"))
TARGET_INPUTS = int(os.environ.get("INKLING_TARGET_INPUTS", "48"))
SPECULATIVE = False
LORA = os.environ.get("INKLING_LORA", "")
LORA_RANK = os.environ.get("INKLING_LORA_RANK", "16")
PORT = 8000
# 0.90 ran out of memory in FlashInfer's autotune on an H100 (it takes ~4 GiB after the KV cache is sized).
GPU_MEM = os.environ.get("INKLING_GPU_MEM", "0.82")

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("halo-runs", version=2)
key_secret = modal.Secret.from_name("inkling-mini-key")

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    # human-docs/modal.md: Halo's sitecustomize shadows Modal's, so install the Modal client into the image.
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' || "
                  f"uv pip install --system --no-cache 'modal=={modal.__version__}'")
    .env({
        "VLLM_SERVER_DEV_MODE": "0",  # no sleep/load-weights/collective routes on a reachable server
        "HF_HOME": "/mnt/halo/hf",
        "HF_HUB_OFFLINE": "1",
        "VLLM_CACHE_ROOT": "/mnt/halo/vllm-cache/inkling-mini",  # torch.compile cache survives cold starts
        # The deploy-time choices, so the container (which re-imports this file) builds the same command.
        "INKLING_SPEC": "1" if SPECULATIVE else "0",
        "INKLING_GPU_MEM": GPU_MEM,
        "INKLING_MERGED_DIR": MODEL,
        "INKLING_LORA": LORA,
        "INKLING_LORA_RANK": LORA_RANK,
    })
)


def serve_command() -> list[str]:
    cmd = [
        "vllm", "serve", MODEL,
        "--served-model-name", *SERVED_NAMES,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--tensor-parallel-size", "1",
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", GPU_MEM,
        "--reasoning-parser", "inkling",
        "--enable-prefix-caching",
        "--uvicorn-log-level", "warning",
    ]
    if SPECULATIVE:
        cmd += ["--speculative-config",
                '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}']
    if LORA:
        pairs = LORA.split()
        if any("=" not in pair or not all(pair.split("=", 1)) for pair in pairs):
            raise ValueError("INKLING_LORA must hold space-separated name=path pairs")
        cmd += ["--enable-lora", "--max-lora-rank", LORA_RANK,
                "--lora-target-modules", "qkvr", "wo_ud", "--lora-modules", *pairs]
    return cmd


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/mnt/halo": volume},
    secrets=[key_secret],
    scaledown_window=IDLE_MINUTES * 60,
    max_containers=MAX_CONTAINERS,
    timeout=24 * 60 * 60,
)
@modal.concurrent(max_inputs=MAX_INPUTS, target_inputs=TARGET_INPUTS)
@modal.web_server(port=PORT, startup_timeout=25 * 60)
def serve() -> None:
    if not os.environ.get("VLLM_API_KEY"):
        raise RuntimeError("the inkling-mini-key secret holds no VLLM_API_KEY: refusing to serve without a key")
    subprocess.Popen(serve_command())


@app.function(image=image, volumes={"/mnt/halo": volume}, memory=65536, timeout=30 * 60)
def probe(out: str) -> None:
    """Dump the vLLM model's parameter dtypes for the merged checkpoint, plus float32 lines of its source."""
    import json
    import re
    from pathlib import Path

    src = Path("/usr/local/lib/python3.14/dist-packages/vllm/models/inkling2/nvidia/model.py")
    text = src.read_text(errors="replace")
    f32_lines = [f"{i + 1}: {l.strip()}" for i, l in enumerate(text.splitlines()) if "float32" in l]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    (Path(out).parent / "vllm-inkling2-model.py").write_text(text)
    for extra in ("lora.py", "attention.py"):
        p = src.parent / extra
        if p.exists():
            (Path(out).parent / f"vllm-inkling2-{extra}").write_text(p.read_text(errors="replace"))
    import subprocess
    lora_dir = Path("/usr/local/lib/python3.14/dist-packages/vllm/lora")
    grep = subprocess.run(["grep", "-rn", "-i", "peft", str(lora_dir)], capture_output=True, text=True)
    (Path(out).parent / "vllm-lora-peft-grep.txt").write_text(grep.stdout)
    print("peft mentions in vllm/lora:", len(grep.stdout.splitlines()))
    print("\n".join(grep.stdout.splitlines()[:30]))
    dtypes = {}
    try:
        import torch
        from vllm.config import CacheConfig, DeviceConfig, ModelConfig, VllmConfig
        from vllm.model_executor.model_loader.loader import get_model

        mc = ModelConfig(model=MODEL, task="generate", tokenizer=MODEL, tokenizer_mode="auto",
                         trust_remote_code=True, dtype="bfloat16", seed=0, max_model_len=4096)
        vllm_config = VllmConfig(model_config=mc, cache_config=CacheConfig(), device_config=DeviceConfig(device="meta"))
        model = get_model(vllm_config=vllm_config)
        dtypes = {n: str(p.dtype).replace("torch.", "") for n, p in model.named_parameters()}
    except Exception as exc:  # noqa: BLE001 - the source grep is the fallback
        print("meta init failed:", repr(exc)[:500])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"param_dtypes": dtypes, "float32_source_lines": f32_lines}, indent=1))
    volume.commit()
    f32 = [n for n, d in dtypes.items() if d == "float32"]
    print("params:", len(dtypes), "float32 params:", len(f32))
    print("\n".join(f32[:100]))
    print("--- float32 source lines:", len(f32_lines))
    print("\n".join(f32_lines[:60]))


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=15 * 60)
def check() -> None:
    """The GPU, driver, vLLM build, and whether this vLLM registers Mini's architecture."""
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
                         capture_output=True, text=True).stdout)
    print(subprocess.run(["python3", "-c", (
        "import sys, vllm, torch; print(sys.version); print('vllm', vllm.__version__, 'torch', torch.__version__,"
        " 'cuda', torch.version.cuda, torch.cuda.get_arch_list());"
        "from vllm.model_executor.models import ModelRegistry as R;"
        "print('Inkling2Loop registered:', 'Inkling2LoopForConditionalGeneration' in R.get_supported_archs())"
    )], capture_output=True, text=True))
    print(sorted(os.listdir(MODEL)))
    print("serve command:", " ".join(serve_command()))
