"""Where the run scripts find the repo, its .env and the item data.

The data stays out of git. `ITEMS_DATA` names its folder; unset, it is `runs/` beside the repo root.
The Modal jobs repeat this rule inline: Modal re-imports their file in a container that has no `pipeline` package.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("ITEMS_DATA") or REPO.parent / "runs").expanduser().resolve()
ENV_FILE = REPO / ".env"
