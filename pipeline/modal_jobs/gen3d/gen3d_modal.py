"""Text-to-3D on Modal for the item probe: generate one mesh per prompt, then turn each mesh into our blocks.

Model: TRELLIS (v1) text-to-3D, microsoft/TRELLIS-text-xlarge (MIT). BLIP-3D was the first choice, but its
weights repo (weikaih/BLIP-3D) is not reachable (401, not public) on Dec 6 2026; `probe` checks again with the
HF token. Outputs are COMPARISON ONLY, never training rows.

    modal run pipeline/modal_jobs/gen3d/gen3d_modal.py --stage probe        # CPU: check BLIP-3D access, download weights to the volume
    modal run pipeline/modal_jobs/gen3d/gen3d_modal.py --stage generate     # one L40S: 10 prompts -> GLB (on the volume and local)
    modal run pipeline/modal_jobs/gen3d/gen3d_modal.py --stage voxelize     # CPU: GLB -> blocks, writes rows.jsonl locally

Weights live in the `halo-runs` volume under gen3d/hf; GLBs under gen3d/trellis-text-xlarge/.
"""
import ast
import json
import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# The rule of pipeline/paths.py, inline: Modal re-imports this file alone in the container.
REPO = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/")
DATA = Path(os.environ.get("ITEMS_DATA") or REPO.parent / "runs").expanduser()
PROMPTS = DATA / "methods10" / "prompts.json"
BATCH_PROMPTS = DATA / "item-probe" / "prompts.json"
FORMAT = REPO / "worlds" / "items" / "format.py"
OUT = DATA / "item-probe" / "gen3d-blip3d"

MODEL = "microsoft/TRELLIS-text-xlarge"
MODEL_SHA = "e0b00432b8e3a8ecee0df806ab1df9f7281f2be4"
DECODERS = "JeffreyXiang/TRELLIS-image-large"
TEXT_ENCODER = "openai/clip-vit-large-patch14"
TRELLIS_COMMIT = "193e0502b5cb3eb5997ec457d5340e95d09b158e"
SEED = 0
GPU = "L40S"
VOL_DIR = "/mnt/halo/gen3d"

app = modal.App("halo-gen3d")
volume = modal.Volume.from_name("halo-runs", version=2)
secret = modal.Secret.from_name("huggingface-secret")

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub==0.26.5", "trimesh==4.5.3", "scipy==1.14.1", "numpy==1.26.4", "pygltflib==1.16.3")
    .env({"HF_HOME": f"{VOL_DIR}/hf"})
    .add_local_file(HERE / "voxelize.py", "/root/voxelize.py")
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.4.0", "torchvision==0.19.0", index_url="https://download.pytorch.org/whl/cu121")
    .pip_install("xformers==0.0.27.post2", index_url="https://download.pytorch.org/whl/cu121")
    .pip_install(
        "numpy==1.26.4", "spconv-cu120==2.3.6", "transformers==4.46.3", "huggingface_hub==0.26.5",
        "safetensors==0.4.5", "pillow==10.4.0", "imageio==2.36.1", "easydict==1.13", "opencv-python-headless==4.10.0.84",
        "scipy==1.14.1", "trimesh==4.5.3", "open3d==0.18.0", "plyfile==1.1", "rembg==2.0.60", "onnxruntime==1.20.1",
        "tqdm", "ninja",
        "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8",
    )
    .run_commands(
        f"git clone https://github.com/microsoft/TRELLIS.git /opt/TRELLIS && cd /opt/TRELLIS && git checkout {TRELLIS_COMMIT} && git submodule update --init --recursive trellis/representations/mesh/flexicubes",
        # FlexiCubes imports only kaolin.utils.testing.check_tensor (an input assertion); a no-op stub avoids the
        # whole kaolin install.
        "mkdir -p /opt/stubs/kaolin/utils && touch /opt/stubs/kaolin/__init__.py /opt/stubs/kaolin/utils/__init__.py"
        " && echo 'def check_tensor(*a, **k): return True' > /opt/stubs/kaolin/utils/testing.py",
    )
    .env({"HF_HOME": f"{VOL_DIR}/hf", "PYTHONPATH": "/opt/TRELLIS:/opt/stubs", "ATTN_BACKEND": "xformers", "SPCONV_ALGO": "native"})
)


@app.function(image=cpu_image, volumes={"/mnt/halo": volume}, secrets=[secret], timeout=40 * 60, cpu=2)
def probe() -> dict:
    """Check whether the BLIP-3D weights are reachable with our token, then cache the TRELLIS weights."""
    from huggingface_hub import HfApi, snapshot_download

    api, info = HfApi(), {}
    for repo in ("weikaih/BLIP-3D",):
        try:
            m = api.model_info(repo)
            info[repo] = {"ok": True, "sha": m.sha, "files": [s.rfilename for s in m.siblings][:50]}
        except Exception as e:  # noqa: BLE001
            info[repo] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    started = time.time()
    snapshot_download(MODEL, revision=MODEL_SHA)
    snapshot_download(DECODERS, allow_patterns=["pipeline.json", "ckpts/ss_dec_*", "ckpts/slat_dec_*"])
    snapshot_download(TEXT_ENCODER, allow_patterns=["*.json", "*.txt", "model.safetensors"])
    for repo in (MODEL, DECODERS, TEXT_ENCODER):
        info[repo] = {"sha": api.model_info(repo).sha}
    volume.commit()
    info["download_seconds"] = round(time.time() - started)
    return info


def _glb_bytes(v, f, c) -> bytes:
    import io

    import numpy as np
    import trimesh
    v = v @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])      # z-up -> y-up, as TRELLIS's own to_glb does
    buf = io.BytesIO()
    trimesh.Trimesh(vertices=v, faces=f, vertex_colors=(np.clip(c, 0, 1) * 255).astype(np.uint8),
                    process=False).export(buf, file_type="glb")
    return buf.getvalue()


def _sample(pipe, text: str, seed: int) -> dict:
    """GPU part of one prompt: sample, decode mesh + Gaussians, copy what `_post` needs to numpy (main thread only)."""
    import numpy as np
    import torch

    t = time.time()
    out = pipe.run(text, seed=seed, formats=["mesh", "gaussian"])
    torch.cuda.synchronize()
    gen_s = time.time() - t
    m, g = out["mesh"][0], out["gaussian"][0]
    return {"gen_s": gen_s,
            "v": m.vertices.detach().cpu().numpy().astype(np.float64),
            "f": m.faces.detach().cpu().numpy().astype(np.int64),
            "c": m.vertex_attrs[:, :3].detach().float().cpu().numpy().astype(np.float64),
            "gx": g.get_xyz.detach().float().cpu().numpy(),
            "gc": g.get_features[:, 0, :].detach().float().cpu().numpy() * 0.28209479177387814 + 0.5,
            "go": g.get_opacity[:, 0].detach().float().cpu().numpy()}


def _post(s: dict, faces: int, knn: int):
    """CPU part: decimate, colour the mesh from the Gaussians, export both GLBs.

    The mesh decoder's own vertex colours are muddy and dark, and TRELLIS's to_glb texture bake needs compiled
    rasterisers. So each (decimated) mesh vertex takes the opacity- and distance-weighted mean colour of its `knn`
    nearest Gaussians (colour = SH DC * C0 + 0.5). Returns (Gaussian-colour GLB, mesh-colour GLB, meta).
    """
    import numpy as np
    import open3d as o3d
    from scipy.spatial import cKDTree

    t = time.time()
    v, f, c = s["v"], s["f"], s["c"]
    raw_faces = len(f)
    if len(f) > faces:
        om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
        om.vertex_colors = o3d.utility.Vector3dVector(np.clip(c, 0, 1))
        om = om.simplify_quadric_decimation(faces)
        v, f, c = np.asarray(om.vertices), np.asarray(om.triangles), np.asarray(om.vertex_colors)
    gx, gc, go = s["gx"], s["gc"], s["go"]
    keep = go > 0.05
    dist, nb = cKDTree(gx[keep]).query(v, k=knn, workers=-1)
    w = go[keep][nb] / (dist + 1e-3)
    gcol = (w[..., None] * gc[keep][nb]).sum(1) / w.sum(1, keepdims=True)
    glbs = _glb_bytes(v, f, gcol), _glb_bytes(v, f, c)
    meta = {"seconds": round(s["gen_s"], 2), "post_seconds": round(time.time() - t, 2), "faces_raw": raw_faces,
            "faces": int(len(f)), "colour_range": [float(gcol.min()), float(gcol.max())],
            "gaussians": int(keep.sum()), "median_nn_dist": float(np.median(dist[:, 0]))}
    return glbs[0], glbs[1], meta


def _make_item(pipe, text: str, seed: int, faces: int, knn: int):
    """One prompt, GPU then CPU part in turn. Returns (Gaussian-colour GLB, mesh-colour GLB, meta)."""
    return _post(_sample(pipe, text, seed), faces, knn)


def _load_pipe():
    from trellis.pipelines import TrellisTextTo3DPipeline
    pipe = TrellisTextTo3DPipeline.from_pretrained(MODEL)
    pipe.cuda()
    return pipe


@app.function(image=gpu_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=[secret], timeout=30 * 60)
def generate(prompts: list, seed: int, faces: int = 100_000, knn: int = 8) -> dict:
    """All prompts in one container: load once, then `_make_item` per prompt. GLBs come back in the result."""
    import torch

    t0 = time.time()
    pipe = _load_pipe()
    load_s = time.time() - t0
    out_dir = Path(VOL_DIR) / "trellis-text-xlarge"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for p in prompts:
        glb, mesh_glb, meta = _make_item(pipe, p["text"], seed, faces, knn)
        (out_dir / f"{p['id']}.glb").write_bytes(glb)
        (out_dir / f"{p['id']}.meshcolour.glb").write_bytes(mesh_glb)
        results[p["id"]] = {**meta, "glb": glb}
        print(p["id"], p["text"], f"{meta['seconds']:.1f}s", meta["faces_raw"], "faces", meta["gaussians"], "gaussians", flush=True)
    volume.commit()
    return {"load_seconds": round(load_s, 1), "total_seconds": round(time.time() - t0, 1), "items": results,
            "gpu": torch.cuda.get_device_name(0)}


# Ground tiles: the prompt text is sent as is. The `hint` (~100 words of block-building instructions) is not sent: it is
# longer than CLIP's 77-token window and talks about boxes and wedges. Trials on terrain-0 and terrain-17 (Dec 6)
# compared the plain text with ", a square flat slab of terrain, ground tile, no objects on it" and with ", a thick
# square block of earth with soil layers on its sides, game diorama base": the plain text matched the prompt best
# (green patchy grass; red layered gorge), the suffixes drifted the colours (tan grass; brown box).
TERRAIN_SUFFIX = ""
BATCH_BUDGET_S = 130 * 60      # stop starting new prompts after this; the function timeout is 150 min


def sent_text(p: dict) -> str:
    return p["text"] + TERRAIN_SUFFIX if p.get("category") == "terrain" else p["text"]


@app.function(image=gpu_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=[secret], timeout=150 * 60,
              cpu=8, memory=32768)
def generate_batch(prompts: list, seed: int, faces: int = 100_000, knn: int = 8, vol_sub: str = "trellis-text-xlarge",
                   budget_s: int = BATCH_BUDGET_S) -> dict:
    """Many prompts, one model load. Each result goes to the volume as it is made (<id>.glb, .meshcolour.glb,
    .json), so a crash or the time budget loses nothing; prompts whose .json is there with the same sent text are skipped."""
    import json as _json

    import torch

    t0 = time.time()
    out_dir = Path(VOL_DIR) / vol_sub
    out_dir.mkdir(parents=True, exist_ok=True)
    def made(p):
        j = out_dir / f"{p['id']}.json"
        return j.exists() and _json.loads(j.read_text()).get("sent_text") == sent_text(p)
    todo = [p for p in prompts if not made(p)]
    # The CPU part of prompt k (_post) runs in one worker process while the GPU samples prompt k+1. A process, not a
    # thread: open3d and trimesh hold the GIL, which slowed the sampling loop when this was a thread. The worker is
    # forked before CUDA starts and never touches the GPU. At most one job is in flight: we wait for it before
    # submitting the next, so memory stays bounded and the order of writes is kept.
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    pool, pending = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("fork")), None
    pool.submit(int, 0).result()        # start the worker now, before CUDA is initialised
    pipe = _load_pipe()
    load_s = time.time() - t0
    done, failed, skipped_budget = [], {}, []

    def finish(job):
        k, p, text, used_seed, seed_errors, fut = job
        try:
            glb, mesh_glb, meta = fut.result()
        except Exception as e:  # noqa: BLE001
            failed[p["id"]] = f"{type(e).__name__}: {str(e)[:300]}"
            print(p["id"], "FAILED", failed[p["id"]], flush=True)
            return
        (out_dir / f"{p['id']}.glb").write_bytes(glb)
        (out_dir / f"{p['id']}.meshcolour.glb").write_bytes(mesh_glb)
        tokens = len(pipe.text_cond_model["tokenizer"](text)["input_ids"])      # with start/end tokens; CLIP keeps 77
        (out_dir / f"{p['id']}.json").write_text(_json.dumps({**meta, "sent_text": text, "clip_tokens": tokens,
                                                              "seed": used_seed, "failed_seeds": seed_errors}))
        done.append(p["id"])
        print(f"[{k + 1}/{len(todo)}]", p["id"], text, f"{meta['seconds']:.1f}s", f"post {meta['post_seconds']:.1f}s",
              f"wall {time.time() - t0:.0f}s", flush=True)
        if len(done) % 10 == 0:
            volume.commit()
            volume.reload()     # see what other runs committed, so made(p) stays current

    for k, p in enumerate(todo):
        if time.time() - t0 > budget_s:
            skipped_budget = [q["id"] for q in todo[k:]]
            break
        if made(p):         # re-check just before making it (another run may have made it since the start)
            continue
        text = sent_text(p)
        # A prompt may carry `try_seeds` (retries of earlier failures): the first seed that works is kept.
        sampled, used_seed, seed_errors = None, None, {}
        for sd in p.get("try_seeds") or [seed]:
            try:
                sampled, used_seed = _sample(pipe, text, sd), sd
                break
            except Exception as e:  # noqa: BLE001  (e.g. spconv on a huge sparse structure)
                seed_errors[str(sd)] = f"{type(e).__name__}: {str(e)[:300]}"
                print(p["id"], f"seed {sd} FAILED", seed_errors[str(sd)][:120], flush=True)
                import torch as _t
                _t.cuda.empty_cache()
        if sampled is None:
            failed[p["id"]] = seed_errors
            print(p["id"], "FAILED", flush=True)
            continue
        if pending:
            finish(pending)
        pending = (k, p, text, used_seed, seed_errors, pool.submit(_post, sampled, faces, knn))
    if pending:
        finish(pending)
    pool.shutdown()
    volume.commit()
    return {"load_seconds": round(load_s, 1), "total_seconds": round(time.time() - t0, 1), "done": done,
            "failed": failed, "skipped_budget": skipped_budget, "gpu": torch.cuda.get_device_name(0)}


@app.function(image=cpu_image, volumes={"/mnt/halo": volume}, timeout=10 * 60, cpu=2)
def voxelize_from_volume(pid: str, n: int, palette: dict, long, colour_mode: str,
                         vol_sub: str = "trellis-text-xlarge", want_glb: bool = True) -> dict:
    """Voxelize a batch GLB straight from the volume; return the blocks plus the GLB and its meta for local copies."""
    import sys
    sys.path.insert(0, "/root")
    from voxelize import voxelize_glb
    d = Path(VOL_DIR) / vol_sub
    glb = (d / f"{pid}.glb").read_bytes()
    out = voxelize_glb(glb, n, palette, long=long, colour_mode=colour_mode)
    return {**out, "glb": glb if want_glb else None, "meta": json.loads((d / f"{pid}.json").read_text())}


@app.function(image=cpu_image, timeout=10 * 60, cpu=2)
def voxelize(glb: bytes, n: int, palette: dict, long: bool, colour_mode: str) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from voxelize import voxelize_glb
    return voxelize_glb(glb, n, palette, long=long, colour_mode=colour_mode)


def read_palette() -> dict:
    """PALETTE from worlds/items/format.py (read only), as {name: hex}."""
    tree = ast.parse(FORMAT.read_text())
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "PALETTE":
            return {k: v[0] for k, v in ast.literal_eval(node.value).items()}
    raise RuntimeError("PALETTE not found")


@app.local_entrypoint()
def main(stage: str = "generate", limit: int = 10, colour_mode: str = "mean", only: str = "", prompts_file: str = "",
         out_dir: str = "", vol_sub: str = "trellis-text-xlarge", hours: float = 0, shard: str = "", glb: bool = True,
         seeds: str = ""):
    """Batch stages take --prompts-file (JSON list or JSONL), --out-dir and --vol-sub (folder in the volume); the
    defaults are the item probe. --hours sets the batch's time budget (default 130 min, timeout 20 min more).
    --shard k/n runs only prompts[k::n] (after dropping those already in rows.jsonl), for n GPUs in parallel.
    --no-glb (batch-voxelize): write rows only and leave the GLBs on the volume (fetch them with fetch_glbs.sh); on a
    slow link the 2 MB GLBs, not the voxelizing, set the pace.
    --seeds "1,2,3" (batch): retry seeds for prompts that failed with seed 0; the first that works is kept and recorded."""
    if stage in ("batch", "batch-voxelize"):
        return batch_main(stage, colour_mode, only, Path(prompts_file) if prompts_file else BATCH_PROMPTS,
                          Path(out_dir) if out_dir else OUT, vol_sub, hours, shard, glb, seeds)
    if stage == "try":      # wording trials: `only` is a JSON file of [{"id", "text", "grid"}]; blocks go next to it
        trials = json.loads(Path(only).read_text())
        print(generate_batch.remote([{**t, "category": "trial"} for t in trials], SEED))
        palette = read_palette()
        res = voxelize_from_volume.starmap([(t["id"], t["grid"], palette, False, colour_mode) for t in trials])
        Path(only).with_suffix(".rows.jsonl").write_text("".join(
            json.dumps({"id": t["id"], "grid": t["grid"], "cells": r["cells"], "notes": r["notes"],
                        "extent": r["extent_cells"]}) + "\n" for t, r in zip(trials, res, strict=False)))
        return
    prompts = json.loads(PROMPTS.read_text())[:limit]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "glb").mkdir(exist_ok=True)
    if stage == "probe":
        info = probe.remote()
        (OUT / "probe.json").write_text(json.dumps(info, indent=1))
        print(json.dumps(info, indent=1))
    elif stage == "generate":
        res = generate.remote(prompts, SEED)
        meta = {"load_seconds": res["load_seconds"], "total_seconds": res["total_seconds"], "gpu": res["gpu"], "items": {}}
        for pid, r in res["items"].items():
            (OUT / "glb" / f"{pid}.glb").write_bytes(r.pop("glb"))
            meta["items"][pid] = r
        (OUT / "generate.json").write_text(json.dumps(meta, indent=1))
        print(json.dumps(meta, indent=1))
    elif stage == "voxelize":
        palette = read_palette()
        gen = json.loads((OUT / "generate.json").read_text())["items"]
        args = [((OUT / "glb" / f"{p['id']}.glb").read_bytes(), p["grid"], palette, p.get("shape") == "long", colour_mode)
                for p in prompts]
        rows = []
        for p, vox in zip(prompts, voxelize.starmap(args), strict=False):
            g = gen[p["id"]]
            notes = vox["notes"] + [f"colour mode {colour_mode}", f"vertex colour range (from Gaussians) {g['colour_range'][0]:.2f}..{g['colour_range'][1]:.2f}",
                                    f"extent {vox['extent_cells']} cells", "colours " + json.dumps(vox["colours"])]
            rows.append({"id": p["id"], "prompt": p, "cells": vox["cells"], "grid": p["grid"],
                         "teacher": {"provider": "modal", "model": MODEL, "version": f"hf {MODEL_SHA}, code {TRELLIS_COMMIT}",
                                     "licence": "MIT"},
                         "comparison_only": True, "seconds": g["seconds"], "notes": "; ".join(notes)})
            print(p["id"], p["text"], len(vox["cells"]), "cells", vox["extent_cells"], vox["notes"], list(vox["colours"])[:4])
        with open(OUT / "rows.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {OUT / 'rows.jsonl'}")


def batch_main(stage: str, colour_mode: str, only: str = "", prompts_file: Path = BATCH_PROMPTS, out: Path = OUT,
               vol_sub: str = "trellis-text-xlarge", hours: float = 0, shard: str = "", glb: bool = True,
               seeds: str = ""):
    """The full probe set minus the rows already in rows.jsonl. Appends rows; never rewrites existing ones."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "glb").mkdir(exist_ok=True)
    rows_path = out / "rows.jsonl"
    have = {json.loads(line)["id"] for line in rows_path.read_text().splitlines()} if rows_path.exists() else set()
    text = prompts_file.read_text()
    all_prompts = json.loads(text) if prompts_file.suffix == ".json" else [json.loads(x) for x in text.splitlines() if x.strip()]
    prompts = [p for p in all_prompts if p["id"] not in have]
    if only:
        prompts = [p for p in prompts if p["id"] in only.split(",")]
    if shard:
        k, n = (int(x) for x in shard.split("/"))
        prompts = prompts[k::n]
    print(f"{len(prompts)} prompts to do ({len(have)} already in rows.jsonl)")
    if stage == "batch":
        if seeds:
            prompts = [{**p, "try_seeds": [int(x) for x in seeds.split(",")]} for p in prompts]
        if hours:
            budget = int(hours * 3600)
            res = generate_batch.with_options(timeout=budget + 20 * 60).remote(prompts, SEED, vol_sub=vol_sub, budget_s=budget)
        else:
            res = generate_batch.remote(prompts, SEED, vol_sub=vol_sub)
        (out / f"batch-{time.strftime('%Y%m%d-%H%M%S')}{'-shard' + shard.replace('/', 'of') if shard else ''}.json").write_text(json.dumps(res, indent=1))
        print({k: (v if not isinstance(v, list) else len(v)) for k, v in res.items()})
        return
    palette = read_palette()
    (out / "png").mkdir(exist_ok=True)
    # Prompts without a `shape` (the CSV set) use the "auto" rule: turn only when clearly longer along z than x.
    args = [(p["id"], p["grid"], palette,
             (p["shape"] == "long" and p.get("category") != "terrain") if "shape" in p else "auto", colour_mode, vol_sub,
             glb)
            for p in prompts]
    ok = 0
    with open(rows_path, "a") as f:
        for p, vox in zip(prompts, voxelize_from_volume.starmap(args, return_exceptions=True), strict=False):
            if isinstance(vox, BaseException):
                print(p["id"], "no result:", str(vox)[:120])
                continue
            if vox["glb"] is not None:
                (out / "glb" / f"{p['id']}.glb").write_bytes(vox["glb"])
            g = vox["meta"]
            cut = [f"CLIP cut at 77 tokens ({g['clip_tokens']} tokens)"] if g.get("clip_tokens", 0) > 77 else []
            used = g.get("seed", SEED)
            if used != SEED:    # a retry: seed 0 failed in the main run, and maybe other seeds in this one
                why = "spconv error on a huge sparse structure"
                tried = ", ".join(["seed 0"] + [f"seed {k}" for k in g.get("failed_seeds", {})])
                cut = [f"seed {used} ({tried} failed: {why})"] + cut
            notes = ([f"sent text: {g['sent_text']}"] if g["sent_text"] != p["text"] else []) + cut + vox["notes"] + [
                f"colour mode {colour_mode}",
                f"vertex colour range (from Gaussians) {g['colour_range'][0]:.2f}..{g['colour_range'][1]:.2f}",
                f"extent {vox['extent_cells']} cells", f"footprint {vox['footprint']:.2f}",
                "colours " + json.dumps(vox["colours"])]
            f.write(json.dumps({"id": p["id"], "prompt": p, "cells": vox["cells"], "grid": p["grid"],
                                "teacher": {"provider": "modal", "model": MODEL,
                                            "version": f"hf {MODEL_SHA}, code {TRELLIS_COMMIT}", "licence": "MIT"},
                                "comparison_only": True, "seconds": g["seconds"],
                                **({"seed": used} if used != SEED else {}), "notes": "; ".join(notes)}) + "\n")
            ok += 1
    print(f"appended {ok} rows to {rows_path}")
