"""Run the offline item eval (item.v1) on one Modal H200 and copy the results back.

    modal run pipeline/modal_jobs/eval_items.py --n 16                       # quick check
    modal run pipeline/modal_jobs/eval_items.py --n 300 --gen-seed 0         # baseline, held out

Uses the Halo Hopper image (transformers inside), the model prefetched on the `halo-runs` volume, and our
`worlds/` package mounted at /opt/proj. Results land in $ITEMS_DATA/evals/<name>. Samples nvidia-smi every 5 s for peak GPU memory.
"""
import json
import os
from pathlib import Path

import modal

# The rule of pipeline/paths.py, inline: Modal re-imports this file alone in the container.
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
DATA = Path(os.environ.get("ITEMS_DATA") or REPO.parent / "runs").expanduser()
WORLDS = REPO / "worlds"
RESULTS = DATA / "evals"

app = modal.App("halo-eval-items")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_OFFLINE": "1", "PYTHONPATH": "/opt/proj", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(WORLDS, "/opt/proj/worlds", ignore=["**/__pycache__", "site/node_modules"])
)
volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=45 * 60)
def run_eval(model: str, adapter: str, n: int, split: str, gen_seed: int, seed: int, batch_size: int,
             max_new_tokens: int, temperature: float, name: str) -> dict:
    import subprocess
    import threading
    import time

    peak = {"mib": 0}
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.strip()
            if out:
                peak["mib"] = max(peak["mib"], int(out.splitlines()[0]))
            time.sleep(5)

    threading.Thread(target=sample, daemon=True).start()
    out_dir = Path("/mnt/halo/evals") / name
    cmd = ["python", "-m", "worlds.eval.run_item_eval", "--model", model, "--n", str(n), "--split", split,
           "--gen_seed", str(gen_seed), "--seed", str(seed), "--batch_size", str(batch_size),
           "--max_new_tokens", str(max_new_tokens), "--temperature", str(temperature), "--visual", "none",
           "--out", str(out_dir)]
    if adapter:
        cmd += ["--adapter", adapter]
    started = time.time()
    proc = subprocess.run(cmd, cwd="/opt/proj", capture_output=True, text=True)
    stop.set()
    volume.commit()
    tail = (proc.stdout + proc.stderr)[-4000:]
    result = {"returncode": proc.returncode, "seconds": round(time.time() - started), "peak_gpu_mib": peak["mib"], "log_tail": tail}
    if (out_dir / "summary.json").exists():
        result["summary"] = json.loads((out_dir / "summary.json").read_text())
        result["items"] = (out_dir / "items.jsonl").read_text()
    return result


@app.local_entrypoint()
def main(n: int = 16, split: str = "held_out", gen_seed: int = 0, seed: int = 0, batch_size: int = 32,
         max_new_tokens: int = 3000, temperature: float = 0.7, model: str = "thinkingmachines/Inkling-2-Mini",
         adapter: str = "", name: str = ""):
    name = name or f"items-inkling2-mini-{'lora' if adapter else 'base'}-{split}-n{n}-gen{gen_seed}-seed{seed}"
    result = run_eval.remote(model, adapter, n, split, gen_seed, seed, batch_size, max_new_tokens, temperature, name)
    local = RESULTS / name
    local.mkdir(parents=True, exist_ok=True)
    if "items" in result:
        (local / "items.jsonl").write_text(result.pop("items"))
        (local / "summary.json").write_text(json.dumps(result["summary"], indent=1))
    (local / "run.json").write_text(json.dumps({k: v for k, v in result.items() if k != "summary"}, indent=1))
    print(result["log_tail"][-1500:])
    print(f"exit {result['returncode']}, {result['seconds']} s, peak GPU {result['peak_gpu_mib']} MiB, results in {local}")
