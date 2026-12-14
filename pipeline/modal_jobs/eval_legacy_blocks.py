"""Score the Dec 9 adapters and compare reasoning effort on a loopback-only vLLM server."""

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import modal

MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133"
ROOT = "http://127.0.0.1:8000"
EFFORTS = ("none", "low", "medium", "high")
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
app = modal.App("halo-legacy-blocks-eval")
volume = modal.Volume.from_name("halo-runs", version=2)
image = (
    modal.Image.from_registry(IMAGE).entrypoint([])
    .run_commands(
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' || "
        f"uv pip install --system --no-cache 'modal=={modal.__version__}'"
    )
    .env({
        "HF_HOME": "/mnt/halo/hf",
        "HF_HUB_OFFLINE": "1",
        "VLLM_CACHE_ROOT": "/mnt/halo/vllm-cache/inkling-mini",
        "VLLM_SERVER_DEV_MODE": "0",
        "PYTHONPATH": "/opt/t7",
    })
    .add_local_dir(REPO / "worlds", "/opt/t7/worlds",
                   ignore=["**/__pycache__", "site", "site/**", "tests", "tests/**"])
    .add_local_file(REPO / "pipeline/modal_jobs/preflight.py", "/opt/t7/pipeline/modal_jobs/preflight.py")
)


def run_eval(model: str, output: Path, *, n: int = 300, seed: int = 0, effort: str = "") -> list[int]:
    if (output / "summary.json").exists():
        raise FileExistsError(output / "summary.json")
    command = [
        sys.executable, "-m", "worlds.eval.run_item_eval",
        "--engine", "vllm", "--model", model, "--server_url", ROOT,
        "--seed", str(seed), "--gen_seed", str(seed), "--split", "held_out", "--n", str(n),
        "--max_new_tokens", "15000", "--temperature", "0.7", "--concurrency", "48",
        "--visual", "none", "--out", str(output),
    ]
    if effort:
        command.extend(("--reasoning_effort", effort))
    print(f"Starting {n}-prompt seed {seed} evaluation for {model}, effort={effort or 'default'}", flush=True)
    subprocess.run(command, check=True, timeout=45 * 60)
    summary = json.loads((output / "summary.json").read_text())
    if summary["n"] != n or summary["request_errors"]:
        raise ValueError(f"{model}: incomplete eval, request errors={summary['request_errors']}")
    volume.commit()
    print(f"Completed {model}: valid={summary['all']['valid_rate']}, composite={summary['all']['composite']}", flush=True)
    with (output / "items.jsonl").open() as rows:
        return [json.loads(row)["output_tokens"] for row in rows]


@contextmanager
def serve(adapters: dict[str, str], output: Path) -> Iterator[None]:
    from pipeline.modal_jobs.preflight import verify_gpu_resources  # noqa: PLC0415

    for folder in adapters.values():
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            if not (path := Path(folder) / name).is_file():
                raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=True)
    verify_gpu_resources(Path("/mnt/halo"))
    command = [
        "vllm", "serve", MODEL, "--revision", REVISION,
        "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", "8000",
        "--tensor-parallel-size", "1", "--max-model-len", "49152",
        "--gpu-memory-utilization", "0.82", "--reasoning-parser", "inkling",
        "--enable-prefix-caching", "--uvicorn-log-level", "warning",
        "--speculative-config", '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}',
        "--enable-lora", "--max-lora-rank", "16", "--max-cpu-loras", "2",
        "--lora-target-modules", "qkvr", "wo_ud",
        "--lora-modules", *(f"{name}={path}" for name, path in adapters.items()),
    ]
    (output / "vllm-command.json").write_text(json.dumps(command, indent=2))
    log = output / "vllm.log"
    with log.open("w") as stream:
        server = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            started = time.monotonic()
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"vLLM exited during startup ({server.returncode})")
                if time.monotonic() - started > 15 * 60:
                    raise TimeoutError("vLLM did not become ready within 15 minutes")
                try:
                    with urllib.request.urlopen(f"{ROOT}/v1/models", timeout=4) as response:
                        served = {row["id"] for row in json.load(response)["data"]}
                    if {MODEL, *adapters} <= served:
                        break
                except OSError:
                    pass
                time.sleep(3)
            print(f"vLLM registered {len(adapters)} adapter(s) after {time.monotonic() - started:.1f}s", flush=True)
            yield
        finally:
            with suppress(ProcessLookupError):
                os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=12)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(server.pid, signal.SIGKILL)
                server.wait()
            volume.commit()
            print("\n".join(log.read_text(errors="replace").splitlines()[-25:]), flush=True)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=110 * 60)
def score(
    adapter_e1: str = "/mnt/halo/adapters/legacy-blocks-e1",
    adapter_e2: str = "/mnt/halo/adapters/legacy-blocks-e2",
    out: str = "/mnt/halo/evals/legacy-blocks-seed0",
) -> None:
    """Score the converted checkpoint 57 and 114 adapters on the historical split."""
    adapters = {"legacy-blocks-e1": adapter_e1, "legacy-blocks-e2": adapter_e2}
    output = Path(out)
    for model in adapters:
        if (summary := output / model / "summary.json").exists():
            raise FileExistsError(summary)
    with serve(adapters, output):
        for model in adapters:
            run_eval(model, output / model)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=150 * 60)
def sweep(
    out: str,
    adapter: str = "/mnt/halo/adapters/legacy-blocks-e2",
) -> None:
    """Verify effort steering, then score the same 100 seed-0 prompts on base and checkpoint 114."""
    output = Path(out)
    output.mkdir(parents=True, exist_ok=False)
    models = {"base": MODEL, "checkpoint-114": "legacy-blocks-e2"}
    with serve({"legacy-blocks-e2": adapter}, output):
        for label, model in models.items():
            counts = {effort: run_eval(model, output / "probe" / label / effort, n=4, effort=effort)
                      for effort in EFFORTS}
            print(f"Probe completion token counts for {label}: {counts}", flush=True)
            if len({tuple(tokens) for tokens in counts.values()}) != len(EFFORTS):
                raise RuntimeError(f"Effort probe for {label} did not distinguish all settings")
        for label, model in models.items():
            for effort in EFFORTS:
                run_eval(model, output / "sweep" / label / effort, n=100, effort=effort)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=90 * 60)
def sweep_checkpoint(
    out: str,
    probe_root: str,
    adapter: str = "/mnt/halo/adapters/legacy-blocks-e2",
) -> None:
    """Run the checkpoint half on its own GPU after the paired effort probe."""
    model = "legacy-blocks-e2"
    counts = set()
    for effort in EFFORTS:
        probe = Path(probe_root) / "probe" / "checkpoint-114" / effort
        summary = json.loads((probe / "summary.json").read_text())
        if summary["model"] != model or summary["n"] != 4 or summary["request_errors"]:
            raise ValueError(f"Incomplete checkpoint 114 probe at {probe}")
        with (probe / "items.jsonl").open() as rows:
            counts.add(tuple(json.loads(row)["output_tokens"] for row in rows))
    if len(counts) != len(EFFORTS):
        raise ValueError("Checkpoint 114 probe did not distinguish all effort settings")
    output = Path(out)
    output.mkdir(parents=True, exist_ok=False)
    with serve({model: adapter}, output):
        for effort in EFFORTS:
            run_eval(model, output / "sweep" / "checkpoint-114" / effort, n=100, effort=effort)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=150 * 60)
def compare(
    adapter: str,
    effort: str,
    out: str,
    final: bool = False,
    reference_adapter: str = "",
) -> None:
    """Score a trained adapter and base on the seed-0 gate or all three final seeds."""
    if effort not in EFFORTS:
        raise ValueError(f"Unknown reasoning effort: {effort}")
    if reference_adapter and final:
        raise ValueError("Compare adapters on seed 0 before running the final seeds")
    seeds, n = ((1, 2, 3), 300) if final else ((0,), 50)
    adapters = {"trained": adapter}
    if reference_adapter:
        adapters["run-a"] = reference_adapter
    models = {"base": MODEL, **{label: label for label in adapters}}
    output = Path(out)
    output.mkdir(parents=True, exist_ok=False)
    with serve(adapters, output):
        for seed in seeds:
            for label, model in models.items():
                run_eval(model, output / f"seed-{seed}" / label, n=n, seed=seed, effort=effort)
