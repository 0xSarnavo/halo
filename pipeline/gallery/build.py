"""Builds the item gallery in $ITEMS_DATA/gallery: index.html, manifest.js (what to list), data/<id>.js (one mesh each)
and thumbs/<hash>.png (a still picture per listed item, cached by content so a rebuild only draws new ones) with
thumbs/<hash>.b.png beside it (the same item as plain blocks, for the list's Blocks switch).

Run from the repo root: uv run -q --no-project --python 3.12 --with numpy python -m pipeline.gallery.build
Pictures are drawn by pipeline/gallery/thumbs.py. A build that finds many missing (over GALLERY_LOCAL_MAX) leaves them in
thumb-jobs.jsonl and says so; `modal run pipeline/modal_jobs/gallery_thumbs.py` then draws them on Modal under the same names.
The old-CSV tab reads ITEMS_CSV (default text_to_voxel_shapes.csv beside $ITEMS_DATA) and is empty without it.
"""
import base64
import csv
import hashlib
import json
import os
import re
import shutil
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from worlds.gen import convert_voxel_csv as cv
from worlds.gen.item_teach import PARTS_TEXT  # noqa: E402
from worlds.items.format import check_item_voxels  # noqa: E402
from worlds.items.guide import build_item_request  # noqa: E402
from worlds.items.lowpoly import DEFAULT_DETAIL  # noqa: E402
from worlds.items.mesh import build_palette, mesh_to_json  # noqa: E402
from worlds.items.voxels import voxelize  # noqa: E402

from pipeline.gallery.thumbs import block_name, cells_salt, draw_job, item_mesh, make_job, thumb_name
from pipeline.paths import DATA

PROBE = DATA / "item-probe"
GLB_DIR = PROBE / "gen3d-blip3d/glb"  # TRELLIS's own meshes, one per prompt id
CSV_FILE = Path(os.environ.get("ITEMS_CSV") or DATA.parent / "text_to_voxel_shapes.csv")
OUT = DATA / "gallery"
MESH_VERSION = "1"  # bump to re-mesh every cached item (also re-meshed when the low-poly detail level changes)
MESHCACHE = OUT / "meshcache"  # <name>.<content hash>.js: finished data files, hard-linked into data/ on a cache hit
DATA_DIR = OUT / "data.new"  # each build writes here, then swaps it in, so a failed build keeps the last good site
WORKERS = int(os.environ.get("GALLERY_WORKERS", 0)) or max(1, (os.cpu_count() or 2) - 1)
MAKERS = [("mistral", "mistral", "Mistral Large 4", "train"), ("meta", "meta", "Muse Spark 1.3", "train"),
          ("codex", "codex", "GPT-6 Sol", "train"), ("luna", "codex-luna", "GPT-6 Luna", "train"),
          ("ink-mini", "inkling-mini", "Inkling 2 Mini", "inkling"),
          ("ink-small", "inkling-small", "Inkling 2 Small", "inkling"),
          ("opus", "comparison-opus", "Claude Opus", "claude"), ("sonnet", "comparison-sonnet", "Claude Sonnet", "claude"),
          ("haiku", "comparison-haiku", "Claude Haiku", "claude"),
          ("qwen", "qwen4-max", "Qwen4-Max", "other"), ("glm", "glm-5.4", "GLM-5.4", "other"),
          ("deepseek", "deepseek-v4-pro", "DeepSeek-V4-Pro", "other"), ("qwen38", "qwen3.8-27b", "Qwen3.8-27B", "other"),
          ("trellis", "gen3d-blip3d", "TRELLIS (3D generator)", "ref")]
BASELINE = "ink-mini"  # the list shows this maker's item for each prompt: Inkling 2 Mini before training
PROBE_THUMB, CSV_THUMB = 384, 240  # px, square
# Missing list pictures are collected while the build runs, then drawn here when there are few (a small incremental
# build) or left in thumb-jobs.jsonl for pipeline/modal_jobs/gallery_thumbs.py when there are many. GALLERY_THUMBS=local draws them
# all here, =modal leaves them all for Modal; GALLERY_LOCAL_MAX sets "few" (default 300 items).
THUMB_MODE = os.environ.get("GALLERY_THUMBS", "auto")
LOCAL_MAX = int(os.environ.get("GALLERY_LOCAL_MAX", 300))
JOBS_DIR = OUT / "thumb-jobs.d"  # each worker appends its jobs to <pid>.jsonl; merged at the end of the build
JOBS_FILE = OUT / "thumb-jobs.jsonl"  # what pipeline/modal_jobs/gallery_thumbs.py reads


# ---- one item: the mesh file for the 3D views and, when asked, its thumbnail
def blocks_json(cells: dict) -> dict:
    """The outer blocks only (a cell with an empty side): the inside never shows, so it is not sent."""
    names = sorted(set(cells.values()))
    index = {n: k for k, n in enumerate(names)}
    sides = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    shown = [(c, n) for c, n in sorted(cells.items())
             if any((c[0] + dx, c[1] + dy, c[2] + dz) not in cells for dx, dy, dz in sides)]
    flat = [v for (x, y, z), n in shown for v in (x, y, z, index[n])]
    if all(0 <= v < 256 for v in flat):  # 4 bytes per block, base64: about a third of the JSON list's size
        return {"b64": base64.b64encode(bytes(flat)).decode(), "palette": build_palette(names)}
    return {"cells": flat, "palette": build_palette(names)}


def link_into(src: Path, dst: Path) -> None:
    """dst becomes the same file as src (a hard link; a copy where links fail). Files are never edited in place."""
    try:
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def make_item(name: str, item: dict, notes: str = "", thumb_size: int = 0, cells: dict | None = None,
              voxels=None) -> str | None:
    """Writes data/<name>.js; returns the thumbnail's file name ("" when none was asked), or None if nothing draws.
    `cells` are bare blocks (no commands); `voxels` the item's own voxels when the caller already has them.
    A finished data file is kept in meshcache/ by a hash of everything that shapes it, so an unchanged item is
    hard-linked, not meshed again."""
    salt = "" if item["commands"] or cells is None else cells_salt(cells)
    key = hashlib.sha1(f"{MESH_VERSION}|{DEFAULT_DETAIL}|{json.dumps(item, sort_keys=True)}|{notes}|{salt}".encode()).hexdigest()[:16]
    cached = MESHCACHE / f"{name}.{key}.js"
    if not cached.exists():
        if cells is None:
            voxels = voxels or voxelize(item)
            cells = voxels.cells
        tmp = cached.with_suffix(f".{os.getpid()}.tmp")
        if not cells:
            tmp.write_text("")
            tmp.replace(cached)
            return None
        body = mesh_to_json(item_mesh(item, voxels, cells))
        body["v"] = [round(v, 2) for v in body["v"]]
        data = json.dumps({"mesh": body, "blocks": blocks_json(cells), "item": item, "notes": notes}, separators=(",", ":"))
        tmp.write_text(f"M({json.dumps(name)},{data});\n")
        tmp.replace(cached)
    elif cached.stat().st_size == 0:  # cached "nothing to draw"
        return None
    link_into(cached, DATA_DIR / f"{name}.js")
    if not thumb_size:
        return ""
    return queue_thumb(item, thumb_size, salt, cells)


def queue_thumb(item: dict, size: int, salt: str, cells: dict | None) -> str:
    """Returns the picture's file name; if it (or its blocks look) is not drawn yet, notes a job for the end of
    the build. Names come from content, so a record can name a picture before it is drawn."""
    name = thumb_name(item, size, salt)
    want = [look for look, file in (("poly", name), ("blocks", block_name(name))) if not (OUT / "thumbs" / file).exists()]
    if want:
        JOBS_DIR.mkdir(exist_ok=True)
        with (JOBS_DIR / f"{os.getpid()}.jsonl").open("a") as f:
            f.write(json.dumps(make_job(item, size, salt, cells, want), separators=(",", ":")) + "\n")
    return name


def write_pngs(pngs: list[tuple[str, bytes]]) -> None:
    for file, png in pngs:
        tmp = OUT / "thumbs" / f".{file}.{os.getpid()}.tmp"
        tmp.write_bytes(png)
        tmp.replace(OUT / "thumbs" / file)


def draw_local(job: dict) -> int:
    try:
        pngs = draw_job(job)
    except Exception as err:  # one broken picture must not stop the build
        print(f"picture {job['name']} not drawn: {err}")
        return 0
    write_pngs(pngs)
    return len(pngs)


def finish_thumbs(pool: ProcessPoolExecutor) -> str:
    """Merges the workers' picture jobs; draws them here when few (or GALLERY_THUMBS=local), else writes
    thumb-jobs.jsonl for Modal. Returns a note for the build's last line."""
    jobs: dict = {}
    for part in sorted(JOBS_DIR.glob("*.jsonl")) if JOBS_DIR.exists() else []:
        for line in part.read_text().splitlines():
            job = json.loads(line)
            if job["name"] in jobs:
                jobs[job["name"]]["want"] = sorted(set(jobs[job["name"]]["want"]) | set(job["want"]))
            else:
                jobs[job["name"]] = job
    shutil.rmtree(JOBS_DIR, ignore_errors=True)
    todo = list(jobs.values())
    if todo and (THUMB_MODE == "local" or (THUMB_MODE == "auto" and len(todo) <= LOCAL_MAX)):
        drawn = sum(pool.map(draw_local, todo, chunksize=4))
        JOBS_FILE.unlink(missing_ok=True)
        return f"; drew {drawn} pictures here"
    if not todo:
        JOBS_FILE.unlink(missing_ok=True)
        return ""
    tmp = JOBS_FILE.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(j, separators=(",", ":")) + "\n" for j in todo))
    tmp.replace(JOBS_FILE)
    return f"; {len(todo)} items need pictures: run `modal run pipeline/modal_jobs/gallery_thumbs.py` from the repo root"


# ---- the probe set: every maker's item for the same prompts
def read_rows(folder: str) -> dict:
    path = PROBE / folder / "rows.jsonl"
    if not path.exists():
        return {}
    return {json.loads(line)["id"]: json.loads(line) for line in path.read_text().splitlines() if line.strip()}


def probe_item(args: tuple) -> tuple:
    k, key, label, group, row = args
    cells = None
    if "cells" in row:  # a 3D generator's mesh turned into blocks: no commands
        cells = {(x, y, z): b for x, y, z, b in row["cells"]}
        row = {**row, "item": {"version": "item.v1", "grid": row["grid"], "commands": []}, "tokens": {"output": 0}}
    thumb = make_item(f"p-{key}-{k}", row["item"], row.get("notes", ""), PROBE_THUMB, cells=cells)
    if thumb is None:
        return k, None
    entry = {"maker": label, "group": group, "key": key, "file": f"p-{key}-{k}", "item": row["item"], "thumb": thumb,
             "cmds": len(row["item"]["commands"]), "out": row["tokens"]["output"]}
    if cells is not None:
        entry["gen"] = generator_facts(row, len(cells))
    return k, entry


def generator_facts(row: dict, blocks: int) -> dict:
    """What the page shows about a 3D generator's row: the teacher fields plus what its notes string says."""
    notes, teacher = row.get("notes", ""), row.get("teacher", {})
    extent = re.search(r"extent \[(\d+), (\d+), (\d+)\]", notes)
    footprint = re.search(r"footprint ([\d.]+)", notes)
    colours = re.search(r"colours (\{.*?\})", notes)
    glb = GLB_DIR / f"{row['id']}.glb"
    return {"model": teacher.get("model"), "version": teacher.get("version"), "licence": teacher.get("licence"),
            "seconds": row.get("seconds"), "blocks": blocks, "extent": [int(v) for v in extent.groups()] if extent else None,
            "footprint": float(footprint.group(1)) if footprint else None,
            "colours": json.loads(colours.group(1)) if colours else {},
            "turned": "turned 90 deg" in notes, "sent": row["prompt"]["text"], "notes": notes,
            "glb": f"g-{row['id']}" if glb.exists() else None}


# ---- TRELLIS meshes as script files (file:// pages cannot fetch): indices narrowed to 16 bits when they fit
def compact_glb(glb: bytes) -> bytes:
    """The same GLB with 32-bit indices rewritten as 16-bit ones when every index fits; else unchanged."""
    json_len = struct.unpack("<I", glb[12:16])[0]
    doc = json.loads(glb[20:20 + json_len])
    bin_start = 20 + json_len + 8
    binary = glb[bin_start:bin_start + struct.unpack("<I", glb[20 + json_len:24 + json_len])[0]]
    narrow = {p["indices"] for m in doc["meshes"] for p in m["primitives"] if "indices" in p
              and doc["accessors"][p["indices"]]["componentType"] == 5125 and doc["accessors"][p["indices"]]["max"][0] < 65535}
    if not narrow:
        return glb
    views, out = {}, bytearray()
    for a in narrow:
        views[doc["accessors"][a]["bufferView"]] = a
    for i, view in enumerate(doc["bufferViews"]):
        data = binary[view.get("byteOffset", 0):view.get("byteOffset", 0) + view["byteLength"]]
        if i in views:
            acc = doc["accessors"][views[i]]
            start = acc.get("byteOffset", 0)
            data = np.frombuffer(data, dtype="<u4", count=acc["count"], offset=start).astype("<u2").tobytes()
            acc["componentType"], acc["byteOffset"] = 5123, 0
        out += b"\0" * (-len(out) % 4)
        view["byteOffset"], view["byteLength"] = len(out), len(data)
        out += data
    out += b"\0" * (-len(out) % 4)
    doc["buffers"][0]["byteLength"] = len(out)
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I", len(text)) + b"JSON" + text + struct.pack("<I", len(out)) + b"BIN\0" + bytes(out)
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


def write_glb_scripts(ids: list[str]) -> None:
    """glb/g-<id>.js calls G(name, base64 GLB); rewritten only when the source GLB is newer."""
    (OUT / "glb").mkdir(exist_ok=True)
    keep = set()
    for pid in ids:
        src, dst = GLB_DIR / f"{pid}.glb", OUT / "glb" / f"g-{pid}.js"
        keep.add(dst.name)
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            continue
        b64 = base64.b64encode(compact_glb(src.read_bytes())).decode()
        dst.write_text(f'G({json.dumps("g-" + pid)},"{b64}");\n')
    for p in (OUT / "glb").iterdir():
        if p.name not in keep:
            p.unlink()


def probe_records(pool: ProcessPoolExecutor) -> list[dict]:
    prompts = json.loads((PROBE / "prompts.json").read_text())
    rows = {key: read_rows(folder) for key, folder, _, _ in MAKERS}
    jobs = [(k, key, label, group, rows[key][p["id"]])
            for k, p in enumerate(prompts, 1) for key, _, label, group in MAKERS
            if rows[key].get(p["id"], {}).get("item") or rows[key].get(p["id"], {}).get("cells")]
    found: dict[int, list] = {}
    for k, entry in pool.map(probe_item, jobs, chunksize=4):
        if entry:
            found.setdefault(k, []).append(entry)
    order = {key: i for i, (key, *_rest) in enumerate(MAKERS)}
    records = []
    for k, p in enumerate(prompts, 1):
        items = sorted(found.get(k, []), key=lambda e: order[e["key"]])
        cover = next((e for e in items if e["key"] == BASELINE), items[0] if items else None)
        records.append({"n": k, "text": p["text"], "cat": p["category"], "grid": p["grid"], "by": cover and cover["maker"],
                        "thumb": cover and cover["thumb"],
                        "id": p["id"], "shape": p.get("shape"), "air": bool(p.get("airborne")),
                        "mods": [f"{m['kind']}: {m['word']}" for m in p.get("modifiers", [])],
                        "terrains": p.get("terrains", []), "tgroup": p.get("group"), "hint": p.get("hint"),
                        "ask": build_item_request(p["text"], p["grid"]),
                        "items": [{x: e[x] for x in ("maker", "group", "file", "thumb", "cmds", "out", "gen") if x in e} for e in items]})
    return records


# ---- the CSV: each row converted to item.v1 by code, then checked
def csv_item(args: tuple) -> dict | None:
    """One old CSV row as a gallery record; the converted item and its checks are cached by the row's content."""
    line, row = args
    key = hashlib.sha1(f"{MESH_VERSION}|{json.dumps(row, sort_keys=True)}".encode()).hexdigest()[:16]
    cached = MESHCACHE / f"csvrec-{line}.{key}.json"
    if cached.exists():
        hit = json.loads(cached.read_text())
        if hit is None:
            return {"_rk": cached.name, "_none": True}
        thumb = make_item(f"c-{line}", hit["item"], "", CSV_THUMB)
        return {**hit["rec"], "thumb": thumb, "_rk": cached.name} if thumb is not None else None
    rec = csv_item_fresh(line, row)
    tmp = cached.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rec and {"rec": {k: v for k, v in rec[0].items() if k != "thumb"}, "item": rec[1]}))
    tmp.replace(cached)
    return {**rec[0], "_rk": cached.name} if rec else {"_rk": cached.name, "_none": True}


def csv_item_fresh(line: int, row: dict) -> tuple | None:
    raw = " ".join(row["enhanced_prompt"].split())
    text = cv.clean_prompt(row["enhanced_prompt"]) or raw[:120]
    try:
        source = json.loads(row["enhanced_completion"])
    except json.JSONDecodeError:
        return None
    if not isinstance(source, dict):
        return None
    best = None
    for origin in cv.ORIGINS:
        try:
            item = cv.convert_item(source, origin)
        except cv.Unmappable:
            return None
        issues, voxels = check_item_voxels(item, False, item["grid"])
        errors = sorted({i.code for i in issues if i.severity == "error"})
        if best is None or not errors:
            best = (item, errors, voxels)
        if not errors:
            break
    item, errors, voxels = best
    thumb = make_item(f"c-{line}", item, "", CSV_THUMB, voxels=voxels)
    if thumb is None:
        return None
    status = "heldout" if cv.names_held_out(text) else ("fails" if errors else "pass")
    return {"id": line, "text": text, "status": status, "why": errors, "grid": item["grid"],
            "cmds": len(item["commands"]), "claimed": cv.claimed_maker(source), "file": f"c-{line}", "thumb": thumb}, item


def csv_records(pool: ProcessPoolExecutor) -> list[dict]:
    if not CSV_FILE.exists():
        print(f"no {CSV_FILE.name}: the old-CSV tab is empty (set ITEMS_CSV)")
        return []
    with CSV_FILE.open(newline="") as f:
        jobs = list(enumerate(csv.DictReader(f), 2))
    return [r for r in pool.map(csv_item, jobs, chunksize=8) if r]  # rows with "_none" are dropped in main


# ---- the CSV rebuild: per prompt the kept item, every candidate with its Opus verdict, and the old CSV item
REBUILD = DATA / "csv-rebuild"
CLEAN = DATA / "csv-clean" / "items.jsonl"
CAND_LABEL = {"m1": "Mistral Large 4, try 1", "m2": "Mistral Large 4, try 2", "m3": "Mistral Large 4, try 3",
              "m4": "Mistral Large 4, try 4", "muse": "Muse Spark 1.3, one try", "luna": "GPT-6 Luna, one try",
              "fix-vibe": "Mistral Large 4, fixed after review", "fix-mistral": "Mistral Large 4, fixed after review",
              "fix-meta": "Muse Spark 1.3, fixed after review", "fix-codex": "GPT-6 Luna, fixed after review"}


def jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file; a half-written last line (a run still appending) is skipped."""
    rows = []
    for line in (path.read_text().splitlines() if path.exists() else []):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def cand_label(cand: str, teacher: dict) -> str:
    label = CAND_LABEL.get(cand, cand)
    if cand in ("m1", "m2", "m3", "m4"):
        label += " (Vibe)" if teacher.get("provider") == "vibe" else " (API)"
    return label


def maker_of(teacher: dict) -> str:
    model = teacher.get("model", "")
    return "mistral" if "mistral" in model else "muse" if "muse" in model else "luna" if "luna" in model else "other"


def cand_item(job: tuple) -> tuple:
    name, item, notes, size = job
    try:
        return name, make_item(name, item, notes or "", size)
    except Exception as err:  # one broken candidate must not stop the build
        print(f"skipped {name}: {err}")
        return name, None


TRELLIS_CSV = REBUILD / "gen3d-trellis/rows.jsonl"


def trellis_item(job: tuple) -> tuple:
    """One TRELLIS row (sent as its raw JSONL line: parsing 2,000 rows of cells in the main process costs GBs)."""
    line, raw = job
    try:
        row = json.loads(raw)
        cells = {(x, y, z): b for x, y, z, b in row.get("cells") or []}
        item = {"version": "item.v1", "grid": row["grid"], "commands": []}
        return line, make_item(f"kt-{line}", item, row.get("notes", ""), CSV_THUMB, cells=cells), len(cells)
    except Exception as err:
        print(f"skipped kt-{line}: {err}")
        return line, None, 0


def trellis_rows(ids: set) -> list[tuple]:
    if not TRELLIS_CSV.exists():
        return []
    jobs = []
    with TRELLIS_CSV.open() as f:
        for raw in f:
            m = re.match(r'\{"id": ?"csv-(\d+)"', raw)
            if m and int(m.group(1)) in ids and '"cells"' in raw:
                jobs.append((int(m.group(1)), raw))
    return jobs


MINI = DATA / "csv-mini2"

# ---- downloaded public datasets: S17-converted item rows, and the prompt-only downloads
EXT_ROWS = DATA / "ext" / "rows.jsonl"  # S17 convert_external.py output: item.v1 rows with prompt_text, source, license
EXT_PICS = DATA / "ext" / "pics.jsonl"  # ext_render.mjs output: {row_id, text, source, license, thumb} rendered HTML scenes
SCRAPE = DATA / "scrape"
EXT_PROMPT_CAP = int(os.environ.get("GALLERY_EXT_PROMPTS", "4000"))  # prompt rows listed in the gallery tab


def ext_records(pool: ProcessPoolExecutor) -> tuple[list[dict], set]:
    """One card per converted external item (mesh + thumb, like any maker's). Empty until S17 has run."""
    items = Items()
    out = []
    for row in jsonl(EXT_ROWS):
        item = row.get("item") or {}
        if not item.get("commands"):
            continue
        name = f"ext-{row.get('row_id') or len(out)}"
        ref = items.ref(name, row, row.get("source") or "ext", item=item)
        out.append({"id": len(out) + 1, "text": row.get("prompt_text") or row.get("title") or "",
                    "source": row.get("source"), "license": row.get("license"), "item": ref})
    for row in jsonl(EXT_PICS):  # rendered dataset scenes: picture cards, no mesh yet
        out.append({"id": len(out) + 1, "text": row.get("text") or "", "source": row.get("source"),
                    "license": row.get("license"), "pic": row.get("thumb")})
    items.draw(pool)
    return out, {r["thumb"] for r in items.refs if r.get("thumb")} | {r["pic"] for r in out if r.get("pic")}


def ext_prompts() -> list[dict]:
    """Prompt-only downloads: BlendNet instructions and the scraped real prompts. Listed, never meshed.
    Streams the big file and stops at the cap — the Mac has 8 GB."""
    out, seen = [], set()

    def add(pid: str, text: str, source: str) -> bool:
        t = text.strip()
        if not t or t.lower() in seen:
            return False
        seen.add(t.lower())
        out.append({"id": pid, "text": t, "source": source})
        return True

    blendnet = SCRAPE / "02-datasets/downloads/hf-FreedomIntelligence-BlendNet/BlendNet.jsonl"
    for r in jsonl(blendnet):
        if len(out) >= EXT_PROMPT_CAP // 2:
            break
        add(f"bn-{r.get('id')}", str(r.get("instruction") or ""), "BlendNet (Apache-2.0)")
    raw = SCRAPE / "03-real-prompts/prompts-raw.jsonl"
    if raw.exists():
        with raw.open() as f:
            for i, line in enumerate(f):
                if len(out) >= EXT_PROMPT_CAP:
                    break
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                add(f"rp-{r.get('id') or i}", str(r.get("text") or ""),
                    f"{r.get('source') or 'scraped'} ({r.get('license') or 'see source'})")
    return out


def mini_rows() -> dict:
    """prompt id -> [(run number, row)] in the old rounds shape, from the 3-phase run in $ITEMS_DATA/csv-mini2:
    run k round 1 = one-shot k (Sol's score); the run Sol picked gets round 2 = Mini's rebuild from Sol's fixes.
    The kept round: the rebuild if valid, else the picked one-shot; before a review, run 1's one-shot."""
    shots = {k: {r.get("id"): r for r in jsonl(MINI / f"one-shot-{k}" / "rows.jsonl")} for k in (1, 2)}
    reviews = {r.get("id"): r for r in jsonl(MINI / "review.jsonl")}
    rebuilds = {r.get("id"): r for r in jsonl(MINI / "rebuild.jsonl")}
    out: dict = {}
    for pid in sorted(set(shots[1]) | set(shots[2])):
        rv, rb = reviews.get(pid), rebuilds.get(pid)
        for k in (1, 2):
            row = shots[k].get(pid)
            if row is None:
                continue
            run = f"run-{k}"
            picked = bool(rv) and rv.get("pick") == run
            critic = {"score": (rv or {}).get("scores", {}).get(run),
                      "looks_like": rv.get("looks_like", "") if picked else "",
                      "problems": rv.get("fixes", []) if picked else []}
            rounds = [{"item": row.get("item"), "notes": row.get("notes", ""), "critic": critic}]
            if picked and rb:
                rounds.append({"item": rb.get("item"), "notes": rb.get("notes", ""), "critic": {}})
            if rv:
                best = (2 if len(rounds) > 1 and rounds[1]["item"] else 1) if picked else 0
            else:
                best = 1 if row.get("item") and (k == 1 or not (shots[1].get(pid) or {}).get("item")) else 0
            out.setdefault(pid, []).append((str(k), {"rounds": rounds, "best_round": best}))
    return out


def verdicts() -> dict:
    """(prompt id, candidate) -> Opus verdicts from every judge-opus pass, in the order they were made."""
    out: dict = {}
    passes = sorted(REBUILD.glob("judge-opus*.jsonl"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 1))
    for path in [p for p in passes if "single" not in p.stem]:
        for row in jsonl(path):
            for cand, v in row.get("verdicts", {}).items():
                out.setdefault((row["id"], cand), []).append(v)
    return out


def per_model(cands: list[dict], mini: list[dict], drawn: dict) -> dict:
    """The list's model picker, kept short: key -> [picture hash (no .png), score] plus, where the card needs it,
    the fix's label or the rebuild's one-shot number. Scores are Opus's for rebuild candidates, Sol's for Mini."""
    t = {}
    for c in cands:
        thumb = c["file"] and drawn.get(c["file"])
        if not thumb:
            continue
        if c["cand"] in ("m1", "m2", "m3", "m4", "muse", "luna"):
            t[c["cand"]] = [thumb[:-4], c["score"]]
        elif c["cand"].startswith("fix") and ("fix" not in t or c["kept"] or (c["score"] or 0) > (t["fix"][1] or 0)):
            t["fix"] = [thumb[:-4], c["score"], c["label"]]
    for m in mini:
        for rd in m["rounds"]:
            thumb = rd["file"] and drawn.get(rd["file"])
            if thumb and rd["round"] == 1:
                t[f"o{m['run']}"] = [thumb[:-4], rd["score"]]
            elif thumb and rd["round"] == 2:
                t["rb"] = [thumb[:-4], rd["score"], int(m["run"])]
    return t


def csv_rebuild(pool: ProcessPoolExecutor, old_records: list[dict]) -> tuple[list[dict], dict]:
    if not (REBUILD / "final.jsonl").exists():
        return [], {}
    old = {r["id"]: r for r in old_records}
    usable = {r["id"] for r in jsonl(CLEAN)}
    final = {r["id"]: r for r in jsonl(REBUILD / "final.jsonl")}
    groups = {r["id"]: r for r in jsonl(REBUILD / "groups.jsonl")}
    pairs = {r["id"]: r for r in jsonl(REBUILD / "pairs.jsonl")}
    seen = verdicts()
    prompts = jsonl(REBUILD / "prompts.jsonl")
    jobs, metas = [], {}
    minis = mini_rows()
    for p in prompts:
        line, kept = int(p["id"].split("-")[1]), final.get(p["id"], {})
        pair = pairs.get(p["id"], {})
        cands = []
        for c in groups.get(p["id"], {}).get("candidates", []):
            key, item = c["candidate"], c.get("item")
            vs = seen.get((p["id"], key), [])
            v = next((x for x in reversed(vs) if x.get("score") == c.get("score")), vs[-1] if vs else {})
            if key == kept.get("candidate"):
                v = kept.get("judge", v)
            ok = isinstance(item, dict) and bool(item.get("commands")) and not c.get("invalid")
            name = f"k-{line}-{key}"
            if ok:  # every candidate gets a list picture: the list can show any model
                jobs.append((name, item, c.get("notes", ""), CSV_THUMB))
            cands.append({"cand": key, "label": cand_label(key, c.get("teacher", {})), "score": c.get("score"),
                          "looks_like": v.get("looks_like", ""), "problems": v.get("problems", []), "file": name if ok else None,
                          "cmds": len(item["commands"]) if ok else 0, "grid": item.get("grid") if ok else None,
                          "kept": key == kept.get("candidate"), "invalid": bool(c.get("invalid")),
                          "pair": "better" if pair.get("better", {}).get("candidate") == key else
                                  "worse" if pair.get("worse", {}).get("candidate") == key else None})
        mini, pick = [], None
        for run, row in minis.get(p["id"], []):
            best = row.get("best_round", 1)
            rounds = []
            for k, rd in enumerate(row.get("rounds") or [], 1):
                item, critic = rd.get("item"), rd.get("critic") or {}
                ok = isinstance(item, dict) and bool(item.get("commands"))
                name = f"km-{line}-{run}-{k}"
                entry = {"round": k, "file": name if ok else None, "cmds": len(item["commands"]) if ok else 0,
                         "grid": item.get("grid") if ok else None, "score": critic.get("score"), "kept": k == best,
                         "looks_like": critic.get("looks_like", ""), "problems": critic.get("problems", [])}
                rounds.append(entry)
                if ok:
                    jobs.append([name, item, rd.get("notes", ""), CSV_THUMB])
                    if entry["kept"] and (pick is None or (entry["score"] or 0) > (pick[1]["score"] or 0)):
                        pick = (run, entry, len(jobs) - 1)
            mini.append({"run": run, "best": best, "rounds": rounds})
        metas[line] = (p, kept, pair, cands, mini, pick)
    drawn = dict(pool.map(cand_item, [tuple(j) for j in jobs], chunksize=8))
    trellis = {line: (thumb, n) for line, thumb, n in pool.map(trellis_item, trellis_rows(set(metas)), chunksize=4) if thumb}
    records = []
    for line, (p, kept, pair, cands, mini, pick) in metas.items():
        for c in cands + [rd for m in mini for rd in m["rounds"]]:
            if c["file"] and drawn.get(c["file"]) is None:
                c["file"] = None
        t = per_model(cands, mini, drawn)
        if line in trellis:
            t["tr"] = [trellis[line][0][:-4], None]
            meta_tr = {"file": f"kt-{line}", "blocks": trellis[line][1]}
        else:
            meta_tr = None
        k = next((c for c in cands if c["kept"]), None)
        teacher = kept.get("teacher", {})
        o = old.get(line)
        why = None if f"csv-{line}" in usable else (
            "the old row could not be converted or drawn" if not o else
            "held-out noun" if o["status"] == "heldout" else
            "fails the checker: " + ", ".join(o["why"]).replace("_", " ") if o["status"] == "fails" else "not in the cleaned set")
        meta = {"cands": cands, "pair": {"gap": pair.get("gap"), "clear": pair.get("clear")} if pair else None,
                "critic": kept.get("critic"), "credit": kept.get("source", {}).get("prompt_credit"), "flags": p.get("flags", []),
                "mini": mini, "trellis": meta_tr}
        (DATA_DIR / f"cg-{line}.js").write_text(f"M({json.dumps(f'cg-{line}')},{json.dumps(meta, separators=(',', ':'))});\n")
        records.append({"id": line, "text": p["text"], "grid": p["grid"], "wave": p.get("wave"), "usable": why is None, "why": why,
                        "ks": kept.get("judge", {}).get("score"), "kc": kept.get("candidate"),
                        "kl": cand_label(kept.get("candidate", ""), teacher), "km": maker_of(teacher),
                        "fix": str(kept.get("candidate", "")).startswith("fix"), "kfile": k and k["file"],
                        "kthumb": k and k["file"] and drawn.get(k["file"]),
                        "old": {"file": o["file"], "thumb": o["thumb"], "cmds": o["cmds"], "claimed": o["claimed"]} if o else None,
                        "n": len(cands), "mini": bool(pick and pick[1]["file"]),
                        "mthumb": pick and pick[1]["file"] and drawn.get(pick[1]["file"]) or None,
                        "ms": pick and pick[1]["score"], "mlab": pick and (f"one-shot {pick[0]}" if pick[1]["round"] == 1 else f"rebuilt after Sol review (from one-shot {pick[0]})"),
                        "t": t})
    kept_rows = list(final.values())
    by_model = {}
    for r in kept_rows:
        t = r.get("teacher", {})
        by_model.setdefault(maker_of(t), {"all": 0, "vibe": 0, "api": 0})
        by_model[maker_of(t)]["all"] += 1
        if maker_of(t) == "mistral":
            by_model["mistral"]["vibe" if t.get("provider") == "vibe" else "api"] += 1
    scores = {}
    for r in kept_rows:
        s = r.get("judge", {}).get("score")
        scores[s] = scores.get(s, 0) + 1
    summary = {"prompts": len(prompts), "usable": sum(r["usable"] for r in records), "kept": len(kept_rows),
               "scores": {str(k): v for k, v in sorted(scores.items(), key=lambda kv: -(kv[0] or 0))}, "by_maker": by_model,
               "fix": sum(r["fix"] for r in records), "pairs": len(pairs), "clear": sum(bool(r.get("clear")) for r in pairs.values()),
               "candidates": sum(r["n"] for r in records), "mini": sum(r["mini"] for r in records)}
    return records, summary


# ---- the Experiments tab: four small studies, each item drawn like the others and listed with its numbers
RUNS = DATA
EXP_THUMB = 240
PILOT = "../image-plan/pilot-1"  # reference pictures, linked relative to the site ($ITEMS_DATA/gallery)


def rows_at(path: Path) -> dict:
    if not path.exists():
        return {}
    return {json.loads(line)["id"]: json.loads(line) for line in path.read_text().splitlines() if line.strip()}


def exp_item(job: tuple) -> tuple:
    name, item, notes = job
    try:
        return name, make_item(name, item, notes or "", EXP_THUMB)
    except Exception as err:  # one broken item must not stop the build
        print(f"skipped {name}: {err}")
        return name, None


class Items:
    """Collects (name, item) jobs; each ref is filled with its thumbnail after the pool has drawn them."""

    def __init__(self):
        self.jobs, self.refs = [], []

    def ref(self, name: str, row: dict | None, label: str, item: dict | None = None) -> dict:
        item = item or (row or {}).get("item")
        ref = {"label": label, "file": None}
        if item and item.get("commands"):
            ref.update(file=name, grid=item["grid"], cmds=len(item["commands"]))
            self.jobs.append((name, item, (row or {}).get("notes", "")))
        self.refs.append(ref)
        return ref

    def draw(self, pool: ProcessPoolExecutor) -> None:
        thumbs = dict(pool.map(exp_item, self.jobs, chunksize=4))
        for ref in self.refs:
            if ref["file"]:
                ref["thumb"] = thumbs.get(ref["file"])
                if not ref["thumb"]:
                    ref["file"] = None


def refine_pilot(items: Items) -> list[dict]:
    out = []
    for key, label in (("mistral", "Mistral Large 4"), ("meta", "Muse Spark 1.3")):
        path = RUNS / f"refine10/prompts-{key}.json"
        if not path.exists():
            continue
        refined, original = rows_at(RUNS / f"refine10/{key}/rows.jsonl"), read_rows(key)
        for k, p in enumerate(json.loads(path.read_text()), 1):
            out.append({"text": p["text"], "maker": label, "items": [
                items.ref(f"x-rf-{key}-{k}-o", original.get(p["source_id"]), "Original"),
                items.ref(f"x-rf-{key}-{k}-s", None, "Scaled by code", p.get("scaled")),
                items.ref(f"x-rf-{key}-{k}-r", refined.get(p["id"]), "Refined")]})
    return out


def picture_ab(items: Items) -> dict:
    base = RUNS / "ab-pictures"
    if not (base / "pairs.json").exists():
        return {"pairs": [], "summary": []}
    pairs, verdicts = json.loads((base / "pairs.json").read_text()), json.loads((base / "opus.json").read_text())
    verdict = {v["i"]: v for v in verdicts}
    pic_rows, text_rows = {}, {}
    out, summary = [], {}
    for i, pair in enumerate(pairs):
        folder = pair["folder"]
        pic_rows.setdefault(folder, rows_at(base / folder / "rows.jsonl"))
        text_rows.setdefault(folder, read_rows(folder))
        v = verdict.get(i, {})
        pid = pair["id"]
        out.append({"n": pair["n"], "text": pair["prompt"], "maker": pair["maker"], "id": pid,
                    "pic": f"{PILOT}/small/{pid}.png", "full": f"{PILOT}/{pid}.png",
                    "winner": v.get("winner"), "scores": v.get("scores", {}), "reason": v.get("reason", ""), "a": pair.get("a"),
                    "items": [items.ref(f"x-ab-{i}-t", text_rows[folder].get(pid), "Text only"),
                              items.ref(f"x-ab-{i}-p", pic_rows[folder].get(pid), "With the picture")]})
        s = summary.setdefault(pair["maker"], {"maker": pair["maker"], "pairs": 0, "picture": 0, "text": 0, "tie": 0, "ts": [], "ps": []})
        s["pairs"] += 1
        if v.get("winner") in ("picture", "text", "tie"):
            s[v["winner"]] += 1
        if v.get("scores"):
            s["ts"].append(v["scores"].get("text", 0))
            s["ps"].append(v["scores"].get("picture", 0))
    rows = []
    for s in summary.values():
        ts, ps = s.pop("ts"), s.pop("ps")
        rows.append({**s, "text_mean": round(sum(ts) / len(ts), 2) if ts else None,
                     "picture_mean": round(sum(ps) / len(ps), 2) if ps else None})
    return {"pairs": out, "summary": rows}


def methods_tests(items: Items) -> list[dict]:
    runs = [("methods10", "mistral", "Mistral Large 4", "Inkling 2 Small", False),
            ("methods10-mini", "inkling-mini", "Inkling 2 Mini", "Claude Opus", True)]
    out = []
    for run, probe_folder, maker, critic, saf_comparison in runs:
        base = RUNS / run
        if not (base / "picks.json").exists():
            continue
        one = read_rows(probe_folder)
        bon = {k: rows_at(base / f"bon-{k}/rows.jsonl") for k in "1234"}
        saf = rows_at(base / "see-and-fix/rows.jsonl")
        prompts = []
        for k, p in enumerate(json.loads((base / "picks.json").read_text()), 1):
            best = str(p.get("best"))
            fix = saf.get(p["id"], {})
            rounds = [{"score": (r.get("critic") or {}).get("score"), "problems": (r.get("critic") or {}).get("problems", [])}
                      for r in fix.get("rounds", [])]
            prompts.append({"text": p["text"], "one_score": p.get("one_try"), "best": best,
                            "best_score": p.get("scores", {}).get(best), "cands": p.get("scores", {}),
                            "verdict": p.get("verdict", {}), "rounds": rounds, "best_round": fix.get("best_round"),
                            "items": [items.ref(f"x-mt-{run}-{k}-1", one.get(p["id"]), "One try"),
                                      items.ref(f"x-mt-{run}-{k}-b", bon[best].get(p["id"]) if best in bon else None, "Best of 4"),
                                      items.ref(f"x-mt-{run}-{k}-f", fix, "See and fix")]})
        out.append({"run": run, "maker": maker, "critic": critic, "saf_comparison": saf_comparison, "prompts": prompts})
    return out


def image_pilot() -> dict:
    path = RUNS / "image-plan/pilot_prompts.json"
    prompts = json.loads(path.read_text())["prompts"] if path.exists() else []
    shown = [{"id": p["id"], "text": p["text"], "grid": p.get("grid"), "pic": f"{PILOT}/small/{p['id']}.png",
              "full": f"{PILOT}/{p['id']}.png"} for p in prompts if (RUNS / "image-plan/pilot-1" / f"{p['id']}.png").exists()]
    anchors = [{"text": label, "pic": f"{PILOT}/{name}", "full": f"{PILOT}/{name}"}
               for name, label in (("anchor-lowpoly.png", "Style anchor, low-poly"), ("anchor-blocks.png", "Style anchor, blocks"))
               if (RUNS / "image-plan/pilot-1" / name).exists()]
    return {"images": shown, "anchors": anchors}


def experiments(pool: ProcessPoolExecutor) -> tuple[dict, set]:
    items = Items()
    exp = {"refine": refine_pilot(items), "ab": picture_ab(items), "methods": methods_tests(items), "pilot": image_pilot()}
    items.draw(pool)
    return exp, {r["thumb"] for r in items.refs if r.get("thumb")}


def folder_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


if __name__ == "__main__":
    start = time.time()
    shutil.rmtree(DATA_DIR, ignore_errors=True)
    shutil.rmtree(JOBS_DIR, ignore_errors=True)
    DATA_DIR.mkdir(parents=True)
    MESHCACHE.mkdir(exist_ok=True)
    (OUT / "thumbs").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        manifest = {"makers": [[label, group] for _, _, label, group in MAKERS], "parts": PARTS_TEXT,
                    "probe": probe_records(pool), "csv": csv_records(pool)}
        manifest["exp"], exp_thumbs = experiments(pool)
        manifest["ext"], ext_thumbs = ext_records(pool)
        manifest["extPrompts"] = ext_prompts()
        csv_keys = {r.pop("_rk") for r in manifest["csv"] if "_rk" in r}
        old_csv = manifest["csv"] = [r for r in manifest["csv"] if not r.get("_none")]
        rebuilt, manifest["csvSummary"] = csv_rebuild(pool, old_csv)
        if rebuilt:
            manifest["csv"] = rebuilt
        thumbs_note = finish_thumbs(pool)
    write_glb_scripts([i["gen"]["glb"][2:] for r in manifest["probe"] for i in r["items"] if i.get("gen", {}).get("glb")])
    # swap in the new data and manifest together; only then prune pictures no page uses any more
    shutil.rmtree(OUT / "data.old", ignore_errors=True)
    if (OUT / "data").exists():
        (OUT / "data").rename(OUT / "data.old")
    DATA_DIR.rename(OUT / "data")
    tmp = OUT / "manifest.js.new"
    tmp.write_text("window.MANIFEST=" + json.dumps(manifest, separators=(",", ":")) + ";\n")
    tmp.replace(OUT / "manifest.js")
    shutil.copy(Path(__file__).with_name("index.html"), OUT / "index.html")
    shutil.rmtree(OUT / "data.old", ignore_errors=True)
    # the cache keeps what this build used: data files linked into data/, and the CSV records it read
    data = OUT / "data"
    for p in MESHCACHE.iterdir():
        name = p.name.split(".")[0]
        live = (p.suffix == ".json" and p.name in csv_keys) or (
            p.suffix == ".js" and ((data / f"{name}.js").exists() and os.path.samefile(p, data / f"{name}.js")
                                   or p.stat().st_size == 0))
        if not live:
            p.unlink()
    used = {r["thumb"] for r in manifest["probe"] + old_csv if r["thumb"]} | exp_thumbs | ext_thumbs
    used |= {r["kthumb"] for r in manifest["csv"] if r.get("kthumb")}
    used |= {i["thumb"] for r in manifest["probe"] for i in r["items"] if i.get("thumb")}
    used |= {r["mthumb"] for r in manifest["csv"] if r.get("mthumb")}
    used |= {v[0] + ".png" for r in manifest["csv"] for v in r.get("t", {}).values()}
    used |= {u.replace(".png", ".b.png") for u in used}  # each picture's blocks version
    for p in (OUT / "thumbs").iterdir():
        if p.name not in used:
            p.unlink()
    mini = sum(bool(r.get("mini")) for r in manifest["csv"])
    print(f"probe {len(manifest['probe'])} prompts, csv {len(manifest['csv'])} items, mini {mini}, "
          f"ext {len(manifest['ext'])} items + {len(manifest['extPrompts'])} prompts in {time.time() - start:.0f} s; "
          f"data {folder_mb(OUT / 'data'):.0f} MB, thumbs {len(used)} files {folder_mb(OUT / 'thumbs'):.1f} MB, "
          f"glb {folder_mb(OUT / 'glb'):.0f} MB, site {folder_mb(OUT) - folder_mb(MESHCACHE):.0f} MB "
          f"(meshcache shares its files with data/){thumbs_note}")
