"""Modal training, merge, dataset, render, adapter export, and token jobs.

    modal run pipeline/modal_jobs/item_jobs.py::render --out /mnt/halo/data/item-v1/t3-render.txt
    modal run pipeline/modal_jobs/item_jobs.py::train --method sft --config /mnt/halo/configs/sft.yaml --timeout-min 40

Set ITEM_JOBS_HF_SECRET to an empty string when all inputs are on the volume.
"""

import os
import shutil
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
hf_secret_name = os.environ.get("ITEM_JOBS_HF_SECRET", "huggingface-secret")
app = modal.App("halo-item-jobs")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env({"PYTHONPATH": "/workspace:/opt/proj", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/mnt/halo/hf",
          "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp",
          "HALO_DATA_ROOT": "/mnt/halo", "HALO_IN_CONTAINER": "1", "ITEM_JOBS_HF_SECRET": hf_secret_name})
    .add_local_dir(REPO / "worlds", "/opt/proj/worlds", ignore=["**/__pycache__", "site/node_modules"])
    .add_local_dir(REPO / "pipeline", "/opt/proj/pipeline", ignore=["**/__pycache__"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secrets = [modal.Secret.from_name(hf_secret_name)] if hf_secret_name else []


def _run(cmd: list[str], minutes: int, output_dir: str | None = None) -> int:
    """Run a bounded command, commit periodically, and print its log tail."""
    import subprocess
    import threading
    import time

    stop = threading.Event()
    peak = [0]
    nvidia_smi = shutil.which("nvidia-smi")

    def watch() -> None:
        last_commit = time.monotonic()
        while not stop.wait(5):
            if nvidia_smi:
                result = subprocess.run([nvidia_smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                        capture_output=True, text=True)
                if result.returncode == 0 and result.stdout.strip():
                    peak[0] = max(peak[0], int(result.stdout.splitlines()[0]))
            if time.monotonic() - last_commit >= 600:
                volume.commit()
                last_commit = time.monotonic()

    threading.Thread(target=watch, daemon=True).start()
    try:
        proc = subprocess.run(cmd, cwd="/workspace", timeout=minutes * 60)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        code = 124
    finally:
        stop.set()
        volume.commit()
    print("peak_gpu_mib", peak[0])
    if output_dir:
        log = Path(output_dir) / "log/run.log"
        if log.exists():
            print("\n".join(log.read_text(errors="replace").splitlines()[-60:]))
    if code:
        raise RuntimeError(f"command exited {code}: {' '.join(cmd)}")
    return code


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=hf_secrets, timeout=6 * 60 * 60)
def train(method: str, config: str, timeout_min: int = 300) -> int:
    """Train one method within a wall-time budget."""
    import re

    from pipeline.modal_jobs.preflight import verify_gpu_resources

    scripts = {"sft": "scripts/training/sft.py", "smpo": "scripts/training/preference/smpo.py",
               "dpo": "scripts/training/preference/dpo.py", "grpo-offline": "scripts/training/grpo/offline.py"}
    if method not in scripts:
        raise ValueError(f"unknown method {method}")
    if not 0 < timeout_min < 360:
        raise ValueError("timeout_min must be between 1 and 359")
    verify_gpu_resources(Path("/mnt/halo"))
    match = re.search(r"^output_dir:\s*(\S+)", Path(config).read_text(), re.MULTILINE)
    return _run(["python", scripts[method], config, "--report_to=none"], timeout_min,
                match.group(1) if match else None)


@app.function(image=image, gpu="H200", memory=131072, volumes={"/mnt/halo": volume}, secrets=hf_secrets, timeout=2 * 60 * 60)
def merge(adapter_dir: str, output_dir: str) -> None:
    """Fold a saved adapter into its base weights."""
    _run(["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter_dir,
          "--output_dir", output_dir, "--device_map", "auto"], 110)
    print(sorted(p.name for p in Path(output_dir).iterdir()))


@app.function(image=image, memory=131072, volumes={"/mnt/halo": volume}, secrets=hf_secrets, timeout=2 * 60 * 60)
def fix_merged(src: str, out: str, config: str) -> None:
    """Rewrite a merged checkpoint for the vLLM image: clean base-style config, every weight bfloat16."""
    import json
    import shutil

    import torch
    from safetensors.torch import load_file, save_file

    src, out, cfg = Path(src), Path(out), Path(config)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.name == "config.json" or p.suffix == ".safetensors":
            continue
        if p.is_dir():
            shutil.copytree(p, out / p.name)
        else:
            shutil.copy2(p, out / p.name)
    (out / "config.json").write_text(json.dumps(json.loads(cfg.read_text()), indent=2) + "\n")
    index = json.loads((src / "model.safetensors.index.json").read_text())
    for shard in sorted(set(index["weight_map"].values())):
        tensors = load_file(str(src / shard))
        n_cast = sum(1 for v in tensors.values() if v.dtype == torch.float32)
        cast = {k: (v.to(torch.bfloat16) if v.dtype == torch.float32 else v) for k, v in tensors.items()}
        save_file(cast, str(out / shard), metadata={"format": "pt"})
        print(shard, "tensors:", len(tensors), "cast f32->bf16:", n_cast)
    volume.commit()
    print(sorted(p.name for p in out.iterdir()))


@app.function(image=image, memory=32768, volumes={"/mnt/halo": volume}, timeout=60 * 60)
def list_dtypes(src: str, out: str) -> None:
    """List every tensor name and dtype of a sharded checkpoint without loading it fully."""
    import json
    from collections import Counter
    from pathlib import Path

    from safetensors import safe_open

    src = Path(src)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    result = {}
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(str(src / shard), framework="pt") as f:
            for k in f.keys():
                result[k] = str(f.get_slice(k).get_dtype())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=0))
    volume.commit()
    print("all dtypes:", Counter(result.values()))
    print("expert dtypes:", Counter(v for k, v in result.items() if ".mlp.experts." in k))
    f32 = sorted(k for k, v in result.items() if v == "torch.float32")
    print("f32 tensors:", len(f32))
    print("\n".join(f32[:80]))


@app.function(image=image, memory=16384, volumes={"/mnt/halo": volume}, secrets=hf_secrets, timeout=60 * 60)
def prep(train: str, test: str, out: str) -> None:
    """Save matching train and test JSONL files as a datasets folder."""
    from datasets import load_dataset

    dataset = load_dataset("json", data_files={"train": train, "test": test})
    dataset.save_to_disk(out)
    print(dataset, dataset["train"].features)
    volume.commit()


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=hf_secrets, timeout=60 * 60)
def render(out: str) -> None:
    """Render the three T3 thinking variants and the item prompt token count."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini",
                                               revision="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9")
    base = [{"role": "system", "content": "Make one item."}, {"role": "user", "content": "A scooter."}]
    answer = {"role": "assistant", "reasoning_content": "Parts: wheels, deck", "content": "item"}
    variants = [base + [answer], [{**m, "reasoning_content": None} for m in base] + [answer],
                base + [{"role": "assistant", "content": "item"}]]
    rendered = [tokenizer.apply_chat_template(v, tokenize=False) for v in variants]
    medium = tokenizer.apply_chat_template(variants[0], tokenize=False, reasoning_effort="medium")
    prompt_text = tokenizer.apply_chat_template(base, tokenize=False, add_generation_prompt=True)
    prompt_tokens = len(tokenizer.encode(prompt_text, add_special_tokens=False))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n\n".join(f"render {i + 1}:\n{text}" for i, text in enumerate(rendered)) +
                         f"\n\nmedium:\n{medium}\nprompt_tokens={prompt_tokens}\n")
    volume.commit()


@app.function(image=image, memory=32768, volumes={"/mnt/halo": volume}, secrets=hf_secrets, timeout=60 * 60)
def export_adapter(adapter_dir: str, output_dir: str) -> None:
    """Export a checkpoint to the engine's adapter layout."""
    if Path(output_dir).exists():
        raise FileExistsError(output_dir)
    _run(["halo", "run", "export-engine-adapter", "--adapter_dir", adapter_dir, "--output_dir", output_dir], 50)
    print(sorted(p.name for p in Path(output_dir).iterdir()))


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=15 * 60)
def convert_mini_adapter(adapter_dir: str, output_dir: str) -> None:
    """Convert Mini's text-attention LoRA on CPU without loading the base model."""
    from pipeline.serving.convert_inkling_mini_adapter import convert_adapter

    count, rank = convert_adapter(Path(adapter_dir), Path(output_dir))
    volume.commit()
    print(f"Converted {count} rank-{rank} tensors to {output_dir}")


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=hf_secrets, timeout=2 * 60 * 60)
def tokens(path: str) -> None:
    """Count prompt, maker thinking, and laid-out answer tokens in a master table."""
    import json

    from transformers import AutoTokenizer
    from worlds.data.build_files import lay_out
    from worlds.items.guide import build_item_guide, build_item_request

    tokenizer = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini",
                                               revision="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9")
    source = Path(path)
    rows = [json.loads(line) for line in source.read_text().splitlines() if line]
    for row in rows:
        turns = [{"role": "system", "content": build_item_guide()},
                 {"role": "user", "content": build_item_request(row["prompt_text"], row["grid"])}]
        prompt_text = tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
        row["tok_prompt"] = len(tokenizer.encode(prompt_text, add_special_tokens=False))
        row["tok_thinking"] = len(tokenizer.encode("\n".join(filter(None, (row.get("parts_line"), row.get("maker_thinking"))))))
        row["tok_answer"] = len(tokenizer.encode(lay_out(row["item"]))) if row.get("item") else 0
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    volume.commit()
