"""Serve Inkling-2-Mini on one GPU and score it, or a LoRA adapter over it, on held-out item prompts.

Run inside Halo's vLLM image (halo:vllm-0.34.0rc1.dev1133), from the repository root:

    python -m worlds.eval.launch_item_eval --model base --seed 1 --out /tmp/items/base
    python -m worlds.eval.launch_item_eval --model <adapter folder or Hugging Face repo> --seed 1 --out /tmp/items/ours

It starts a local vLLM server, runs worlds.eval.run_item_eval against it and stops the server.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
BASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
ADAPTER_NAME = "item"
STARTUP_SECONDS = 30 * 60


def resolve_adapter(model: str) -> str | None:
    """The local adapter folder for `model`, downloading a Hugging Face repo; None for the base model."""
    if model in ("base", BASE_MODEL):
        return None
    folder = Path(model)
    if not folder.is_dir():
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        folder = Path(snapshot_download(model))
    if not (folder / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"{folder} has no adapter_model.safetensors")
    return str(folder)


def build_server_command(adapter: str | None, port: int) -> list[str]:
    """The vLLM launch line; base and adapter share every flag except the adapter itself."""
    command = [
        "vllm", "serve", BASE_MODEL, "--revision", BASE_REVISION, "--served-model-name", BASE_MODEL,
        "--host", "127.0.0.1", "--port", str(port), "--max-model-len", "49152",
        "--gpu-memory-utilization", "0.82", "--reasoning-parser", "inkling", "--enable-prefix-caching",
        "--uvicorn-log-level", "warning", "--speculative-config",
        '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}',
        "--enable-lora", "--max-lora-rank", "16", "--max-cpu-loras", "2",
        "--lora-target-modules", "qkvr", "wo_ud",
    ]  # fmt: skip
    return [*command, "--lora-modules", f"{ADAPTER_NAME}={adapter}"] if adapter else command


def wait_until_ready(server: subprocess.Popen, url: str) -> None:
    """Return once the server answers; raise if it exits or takes longer than STARTUP_SECONDS."""
    deadline = time.monotonic() + STARTUP_SECONDS
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited during startup with code {server.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=5):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(3)
    raise TimeoutError("vLLM did not become ready")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="'base', an adapter folder, or an adapter's Hugging Face repo")
    parser.add_argument("--seed", type=int, required=True, help="sets both the prompts and the sampling")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    adapter = resolve_adapter(args.model)
    url = f"http://127.0.0.1:{args.port}"
    server = subprocess.Popen(build_server_command(adapter, args.port), start_new_session=True)
    try:
        wait_until_ready(server, url)
        subprocess.run([
            sys.executable, "-m", "worlds.eval.run_item_eval", "--engine", "vllm", "--server_url", url,
            "--model", ADAPTER_NAME if adapter else BASE_MODEL, "--n", str(args.n), "--split", "held_out",
            "--seed", str(args.seed), "--gen_seed", str(args.seed), "--max_new_tokens", "15000",
            "--temperature", "0.7", "--concurrency", "48", "--reasoning_effort", "none", "--visual", "none",
            "--out", str(args.out),
        ], check=True)  # fmt: skip
    finally:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()
