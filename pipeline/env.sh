# Sourced by the pipeline's shell scripts after they set HERE (their own folder, pipeline/<part>):
# REPO is the repo root and the working folder, DATA the item data (ITEMS_DATA, default runs/ beside the repo,
# the same rule as pipeline/paths.py). Python scripts run as modules from REPO: python -m pipeline.<part>.<name>.
REPO=$(cd "$HERE/../.." && pwd)
DATA=${ITEMS_DATA:-$(cd "$REPO/.." && pwd)/runs}
export ITEMS_DATA=$DATA
cd "$REPO" || exit 1
