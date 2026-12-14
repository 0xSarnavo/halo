"""Report the resources available to a Modal GPU job before loading a model."""

import subprocess
from pathlib import Path


def verify_gpu_resources(volume: Path) -> None:
    """Check that NVIDIA tooling, the data mount, and host memory are visible."""
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"], check=True)
    subprocess.run(["df", "-h", str(volume)], check=True)
    with Path("/proc/meminfo").open() as memory:
        print(next(line.strip() for line in memory if line.startswith("MemAvailable:")), flush=True)  # noqa: T201
