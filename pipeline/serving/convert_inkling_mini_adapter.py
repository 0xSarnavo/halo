"""Convert a Halo Inkling-2-Mini attention LoRA for the pinned vLLM image.

Run with ``python -m pipeline.serving.convert_inkling_mini_adapter INPUT OUTPUT``.
The output is a serving adapter over the original quantized checkpoint.
"""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import load_file, save_file

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
# Use vLLM's checkpoint names. Its Inkling2QKVRWithLoRA packs the four
# trained shards and leaves gate_attn and attn_sink_proj without a delta.
# The release uses the same projection dimensions in full and sliding attention.
# Values are (checkpoint module, input width, output width).
PROJECTIONS = {
    "q_proj": ("wq_du", 2304, 3072),
    "k_proj": ("wk_dv", 2304, 1024),
    "v_proj": ("wv_dv", 2304, 1024),
    "relative_position_bias": ("wr_du", 2304, 384),
    "o_proj": ("wo_ud", 3072, 2304),
}
KEY = re.compile(
    r"(?:base_model\.model\.)?model\.language_model\.layers\.(\d+)"
    r"\.self_attn\.([^.]+)\.linear\.lora_([AB])\.weight"
)
MAX_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)


def convert_adapter(adapter_dir: Path, output_dir: Path) -> tuple[int, int]:
    """Publish the converted directory and return its tensor count and rank."""
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(output_dir)
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config.get("base_model_name_or_path") != BASE_MODEL:
        raise ValueError(f"Expected a PEFT LoRA checkpoint trained on {BASE_MODEL}")
    rank = config.get("r")
    alpha = config.get("lora_alpha")
    if type(rank) is not int or not 0 < rank <= MAX_LORA_RANKS[-1] or type(alpha) is not int or alpha <= 0:
        raise ValueError("Expected a positive integer LoRA rank (at most 512) and alpha")
    if config.get("bias", "none") != "none" or config.get("task_type") not in (None, "CAUSAL_LM"):
        raise ValueError("Expected a bias-free causal language model adapter")
    # vLLM accepts rsLoRA. Rank and alpha overrides would need their module
    # patterns translated too, so refuse them for these uniform-rank runs.
    for feature in (
        "modules_to_save", "use_dora", "lora_bias", "alora_invocation_tokens", "layer_replication",
        "use_bdlora", "use_qalora", "rank_pattern", "alpha_pattern", "target_parameters",
        "trainable_token_indices",
    ):
        if config.get(feature):
            raise ValueError(f"Unsupported Mini adapter setting: {feature}")
    init = config.get("init_lora_weights", True)
    if not isinstance(init, bool) and (
        not isinstance(init, str) or init.lower() not in {"gaussian", "eva", "orthogonal", "mica", "lora_ga"}
    ):
        raise ValueError(f"Unsupported vLLM LoRA initialization: {init!r}")

    source = load_file(adapter_dir / "adapter_model.safetensors", device="cpu")
    if not source:
        raise ValueError("The adapter contains no tensors")
    converted = {}
    targets = set()
    for name, tensor in source.items():
        match = KEY.fullmatch(name)
        if match is None or match[2] not in PROJECTIONS or not 0 <= int(match[1]) < 24:
            raise ValueError(f"Unsupported Mini attention LoRA tensor: {name}")
        layer, projection, side = match.groups()
        target, in_features, out_features = PROJECTIONS[projection]
        module = f"base_model.model.model.llm.layers.{int(layer)}.attn.{target}"
        key = f"{module}.lora_{side}.weight"
        if key in converted:
            raise ValueError(f"Multiple source tensors map to {key}")
        expected_shape = (rank, in_features) if side == "A" else (out_features, rank)
        if tensor.shape != expected_shape or not tensor.is_floating_point():
            raise ValueError(f"{name} must be a floating point LoRA matrix of shape {expected_shape}")
        converted[key] = tensor
        targets.add(target)

    for key in converted:
        module = key.rsplit(".lora_", 1)[0]
        if f"{module}.lora_A.weight" not in converted or f"{module}.lora_B.weight" not in converted:
            raise ValueError(f"Unpaired LoRA tensors for {module}")

    config["target_modules"] = sorted(targets)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mini-adapter-", dir=output_dir.parent) as temp:
        staged = Path(temp) / "adapter"
        staged.mkdir()
        save_file(converted, staged / "adapter_model.safetensors", metadata={"format": "pt"})
        (staged / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
        staged.rename(output_dir)
    return len(converted), rank


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    count, rank = convert_adapter(args.adapter_dir, args.output_dir)
    server_rank = next(value for value in MAX_LORA_RANKS if value >= rank)
    print(f"Wrote {count} tensors at rank {rank} to {args.output_dir}; use INKLING_LORA_RANK={server_rank}")


if __name__ == "__main__":
    main()
