"""Extract renderable HTML scenes from the downloaded public datasets into $ITEMS_DATA/ext/html.jsonl.

Reads only datasets with verdict "allowed" in $ITEMS_DATA/scrape/02-datasets/datasets.jsonl whose
download folder exists. For each row with an assistant message holding a ```html block, writes one
line: {row_id, text, source, license, html}. Parquet via pyarrow (uv --with pyarrow), jsonl natively.

Run from the repo root:
  uv run -q --no-project --python 3.12 --with pyarrow python -m pipeline.gallery.ext_extract
"""

import json
import re
from pathlib import Path

from pipeline.paths import DATA

SCRAPE = DATA / "scrape" / "02-datasets"
OUT = DATA / "ext" / "html.jsonl"
HTML_RE = re.compile(r"```html\s*(.*?)```", re.S | re.I)


def datasets() -> list[dict]:
    rows = [json.loads(l) for l in (SCRAPE / "datasets.jsonl").read_text().splitlines() if l.strip()]
    return [r for r in rows if r.get("verdict") == "allowed" and (SCRAPE / "downloads" / r["id"]).exists()]


def rows_of(ds: dict):
    """(row_id, text, html) per scene row of one dataset download."""
    base = SCRAPE / "downloads" / ds["id"]
    if (base / "data").exists() and any((base / "data").glob("*.parquet")):
        import pyarrow.parquet as pq

        for pqfile in sorted((base / "data").glob("*.parquet")):
            for r in pq.read_table(pqfile).to_pylist():
                text = next((m["content"] for m in r.get("messages") or []
                             if m.get("role") == "user"), r.get("title") or r.get("instruction") or "")
                html = next((m["content"] for m in r.get("messages") or []
                             if m.get("role") == "assistant"), "")
                m = HTML_RE.search(html)
                if m and text:
                    yield f"{ds['id']}:{r.get('id')}", str(text)[:500], m.group(1)
    elif (base / "data").exists():
        for jl in sorted((base / "data").glob("*.jsonl")) + sorted(base.glob("*.jsonl")):
            for line in jl.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = next((m["content"] for m in r.get("messages") or []
                             if m.get("role") == "user"), r.get("instruction") or r.get("prompt") or "")
                html = next((m["content"] for m in r.get("messages") or []
                             if m.get("role") == "assistant"), "")
                m = HTML_RE.search(html)
                if m and text:
                    yield f"{ds['id']}:{r.get('uid') or r.get('id')}", str(text)[:500], m.group(1)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with OUT.open("w") as f:
        for ds in datasets():
            for row_id, text, html in rows_of(ds):
                f.write(json.dumps({"row_id": row_id, "text": text, "source": ds["id"],
                                    "license": ds.get("license") or "unknown", "html": html}) + "\n")
                n += 1
    print(f"{n} scenes -> {OUT}")


if __name__ == "__main__":
    main()
