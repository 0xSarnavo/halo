"""Inkling-2-Mini on a HuggingFace Inference Endpoint: the same vLLM server as
pipeline/modal_jobs/serve_inkling_mini.py, in Halo's vLLM image as a custom container, on one H200.

A backup for the maker's `inkling` provider (worlds/gen/teach.py, provider `hf-inkling`). HF_TOKEN comes from the
repo's .env; the endpoint is "authenticated", so a call needs a token of the namespace's owner (Bearer HF_TOKEN).

    python -m pipeline.serving.hf_endpoint create        # create it (min 0 replicas: scales to zero when idle)
    python -m pipeline.serving.hf_endpoint status        # state and URL (the URL goes in .env as HF_INKLING_URL)
    python -m pipeline.serving.hf_endpoint pause         # off: no replica, no bill, calls fail until resume
    python -m pipeline.serving.hf_endpoint resume        # back on (a cold start, ~the first start's time)
    python -m pipeline.serving.hf_endpoint scale-to-zero # drop the replica now; the next call wakes it
    python -m pipeline.serving.hf_endpoint delete

HF downloads the pinned snapshot to /repository before the container starts; vLLM serves it from there.
Not created yet: on Dec 8 HF refused `create` with "Payment method required" for both namespaces.
"""

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from worlds.gen.teach import read_env_file

API = "https://api.endpoints.huggingface.cloud/v2/endpoint"
NAME = "inkling-2-mini"
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133"
MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"  # the snapshot the Modal volume holds
PORT = 8000
IDLE_MINUTES = 15  # HF's scale-to-zero timeout
# Flags copied from serve_inkling_mini.py serve_command(): keep the two in step.
SERVE_ARGS = [
    "serve", "/repository",
    "--served-model-name", MODEL, MODEL.lower(),
    "--host", "0.0.0.0", "--port", str(PORT),
    "--tensor-parallel-size", "1",
    "--max-model-len", "49152",
    "--gpu-memory-utilization", "0.82",
    "--reasoning-parser", "inkling",
    "--enable-prefix-caching",
    "--uvicorn-log-level", "warning",
    "--speculative-config", '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}',
]  # fmt: skip


def spec(instance: str, size: str) -> dict:
    return {
        "name": NAME,
        "type": "authenticated",
        "compute": {
            "accelerator": "gpu",
            "instanceType": instance,
            "instanceSize": size,
            "geoRegion": "us",
            "scaling": {"minReplica": 0, "maxReplica": 1, "scaleToZeroTimeout": IDLE_MINUTES},
        },
        "model": {
            "repository": MODEL,
            "revision": REVISION,
            "framework": "custom",
            "task": "text-generation",
            "image": {"custom": {"url": IMAGE, "healthRoute": "/health", "port": PORT}},
            "command": ["vllm"],
            "args": SERVE_ARGS,
            "env": {"HF_HUB_OFFLINE": "1", "VLLM_SERVER_DEV_MODE": "0"},
        },
    }


def call(method: str, path: str, body: dict | None = None) -> dict:
    request = urllib.request.Request(
        f"{API}/{path}",
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            text = response.read()
    except urllib.error.HTTPError as err:
        raise SystemExit(f"HF returned HTTP {err.code}: {err.read()[:600].decode(errors='replace')}") from None
    return json.loads(text) if text else {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage the Inkling-2-Mini HF Inference Endpoint.")
    parser.add_argument("action", choices=("create", "status", "pause", "resume", "scale-to-zero", "delete"))
    parser.add_argument("--namespace", default="Sarnavo")
    parser.add_argument("--instance", default="nvidia-h200")
    parser.add_argument("--size", default="x1")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()
    if args.env_file.exists():
        read_env_file(args.env_file)
    path = f"{args.namespace}/{NAME}"
    if args.action == "create":
        data = call("POST", args.namespace, spec(args.instance, args.size))
    elif args.action == "status":
        data = call("GET", path)
    elif args.action == "delete":
        data = call("DELETE", path)
    else:
        data = call("POST", f"{path}/{args.action}")
    status = data.get("status") or {}
    print(json.dumps({"state": status.get("state"), "message": status.get("message"), "url": status.get("url"),
                      "replicas": {k: status.get(k) for k in ("readyReplica", "targetReplica")}}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
