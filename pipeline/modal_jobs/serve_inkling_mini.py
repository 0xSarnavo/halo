"""Serve thinkingmachines/Inkling-2-Mini as a private OpenAI-compatible chat endpoint on Modal (vLLM, one GPU).

The maker script calls it as provider `modal-inkling` (worlds/gen/teach.py), with MODAL_INKLING_URL and
MODAL_INKLING_KEY from the repo's .env. Run from the repo root.

    modal run pipeline/modal_jobs/serve_inkling_mini.py::check     # one GPU for ~2 min: driver, vLLM build, Mini registered
    modal deploy pipeline/modal_jobs/serve_inkling_mini.py         # the endpoint; scales to zero after IDLE_MINUTES
    INKLING_MAX_CONTAINERS=3 modal deploy pipeline/modal_jobs/serve_inkling_mini.py   # up to 3 GPU copies
    modal app stop halo-inkling-mini                 # take it down

Image: Halo's shared Inkling 2 vLLM image, `halo:vllm-0.34.0rc1.dev1133` on ECR Public. It is Halo's
Dockerfile.vllm built with VLLM_ENGINE=inkling2, moved on Halo main (#363, Dec 4) to vLLM main at 647a768.
The 1.3.0 tag (`vllm-0.1.dev25249`) is built for Blackwell only (TORCH_CUDA_ARCH_LIST 10.0/10.3) and predates
vLLM's Inkling-2-Mini support, so it cannot serve Mini on an H100/H200. Mini needs vLLM main / 0.35.0
(recipes.vllm.ai/thinkingmachines/Inkling-2-Mini), which this image is; it also builds sm90.

Weights: read from the `halo-runs` volume (HF cache under /mnt/halo/hf, put there by prefetch_inkling.py),
offline, so nothing is downloaded. Auth: vLLM's own bearer check (`VLLM_API_KEY` from the Modal secret
`inkling-mini-key`) on every /v1 route; /health stays open. Dev routes are off.
"""
import os
import subprocess

import modal

APP_NAME = "halo-inkling-mini"
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133"
MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"  # the snapshot on the volume
# Both spellings, so a request with OpenRouter's lowercase id works too.
SERVED_NAMES = [MODEL, "thinkingmachines/inkling-2-mini"]
GPU = os.environ.get("INKLING_GPU", "H100")
IDLE_MINUTES = 5
MAX_MODEL_LEN = 49152  # a repair round resends the first reply: ~20k in plus up to 16k out
MAX_INPUTS = 128  # requests one container takes at once (the client decides how many are open); vLLM batches them
# GPU copies. With more than one, Modal starts another copy when the open calls per copy pass TARGET_INPUTS
# (48 ran on one H100 with nothing waiting and the KV cache at most 65% full) and routes no call to a copy
# until its port answers.
MAX_CONTAINERS = int(os.environ.get("INKLING_MAX_CONTAINERS", "1"))
TARGET_INPUTS = int(os.environ.get("INKLING_TARGET_INPUTS", "48"))
SPECULATIVE = os.environ.get("INKLING_SPEC", "1") == "1"  # the DSpark draft that ships in mtp.safetensors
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
        "INKLING_LORA": LORA,
        "INKLING_LORA_RANK": LORA_RANK,
    })
)


def serve_command() -> list[str]:
    cmd = [
        "vllm", "serve", MODEL,
        "--revision", REVISION,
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
    snap = f"/mnt/halo/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/{REVISION}"
    print(sorted(os.listdir(snap)))
    print("serve command:", " ".join(serve_command()))
