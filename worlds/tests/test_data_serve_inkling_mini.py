"""LoRA serve command tests without importing Modal."""

import ast
from pathlib import Path


def command(lora=""):
    source = Path(__file__).resolve().parents[2] / "pipeline/modal_jobs/serve_inkling_mini.py"
    tree = ast.parse(source.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "serve_command")
    scope = {"MODEL": "thinkingmachines/Inkling-2-Mini", "REVISION": "revision",
             "SERVED_NAMES": ["thinkingmachines/Inkling-2-Mini", "thinkingmachines/inkling-2-mini"],
             "PORT": 8000, "MAX_MODEL_LEN": 49152, "GPU_MEM": "0.82", "SPECULATIVE": True,
             "LORA": lora, "LORA_RANK": "16"}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), scope)
    return scope["serve_command"]()


def test_unset_matches_original_flags():
    cmd = command()
    assert "--enable-lora" not in cmd
    assert cmd[:3] == ["vllm", "serve", "thinkingmachines/Inkling-2-Mini"]
    assert "--speculative-config" in cmd


def test_one_lora_pair():
    cmd = command("item=/mnt/halo/adapters/item")
    assert all(flag in cmd for flag in ("--enable-lora", "--max-lora-rank", "--lora-target-modules", "--lora-modules"))
    assert cmd[cmd.index("--lora-modules") + 1] == "item=/mnt/halo/adapters/item"
    assert cmd[cmd.index("--max-lora-rank") + 1] == "16"
