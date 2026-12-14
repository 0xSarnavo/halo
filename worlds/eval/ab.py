"""A blind A/B page: two rendered worlds per prompt, sides shuffled, and buttons to pick the better one.

Used for the guide test, the bake-off, grader validation and the final comparison. Choices stay in the
page and download as JSON (which source won each pair, never shown while choosing):

    python -m worlds.eval.ab --pairs pairs.json --out /tmp/ab/index.html

`pairs.json` is a list of {"prompt", "a": {"name", "page"}, "b": {"name", "page"}} with paths to built pages.
"""

import argparse
import json
import random
from pathlib import Path

_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Blind A/B</title>
<style>
:root{{--bg:#16181c;--fg:#eceae6;--muted:#9a9a9a;--accent:#e0a050}}
body{{margin:0;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}}
header{{padding:10px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}}
#prompt{{font-size:16px;flex:1 1 400px}} .muted{{color:var(--muted)}}
main{{display:grid;grid-template-columns:1fr 1fr;gap:8px;padding:0 8px;height:calc(100vh - 150px)}}
iframe{{width:100%;height:100%;border:0;border-radius:6px;background:#000}}
footer{{display:flex;gap:10px;justify-content:center;padding:10px;flex-wrap:wrap}}
button{{background:#2a2d33;color:var(--fg);border:1px solid #444;border-radius:6px;padding:10px 18px;font-size:15px;cursor:pointer}}
button:hover{{border-color:var(--accent)}} textarea{{width:min(600px,90vw);height:36px;background:#202328;color:var(--fg);border:1px solid #444;border-radius:6px}}
@media (max-width:700px){{main{{grid-template-columns:1fr;height:auto}} iframe{{height:45vh}}}}
</style></head><body>
<header><b id="count"></b><span id="prompt"></span><button id="dl">Download results</button></header>
<main><iframe id="left"></iframe><iframe id="right"></iframe></main>
<footer><button data-pick="left">← Left better (1)</button><button data-pick="tie">Tie (2)</button>
<button data-pick="right">Right better (3) →</button><button data-pick="skip" class="muted">Skip</button>
<textarea id="note" placeholder="Optional note on this pair"></textarea></footer>
<script>
const PAIRS = {pairs};
const KEY = "ab-results-" + {key};
let results = []; try {{ results = JSON.parse(localStorage.getItem(KEY) || "[]"); }} catch (e) {{}}
let i = results.length;
function show() {{
  if (i >= PAIRS.length) {{ document.getElementById("prompt").textContent = "Done. Download the results."; return; }}
  const p = PAIRS[i];
  document.getElementById("count").textContent = (i + 1) + " / " + PAIRS.length;
  document.getElementById("prompt").textContent = p.prompt;
  document.getElementById("left").src = p.left.page;
  document.getElementById("right").src = p.right.page;
  document.getElementById("note").value = "";
}}
function pick(choice) {{
  if (i >= PAIRS.length) return;
  const p = PAIRS[i];
  const winner = choice === "left" ? p.left.name : choice === "right" ? p.right.name : choice;
  results.push({{ prompt: p.prompt, left: p.left.name, right: p.right.name, choice, winner,
                  note: document.getElementById("note").value, at: new Date().toISOString() }});
  try {{ localStorage.setItem(KEY, JSON.stringify(results)); }} catch (e) {{}}
  i++; show();
}}
document.querySelectorAll("[data-pick]").forEach((b) => b.onclick = () => pick(b.dataset.pick));
document.addEventListener("keydown", (e) => {{
  if (e.target.tagName === "TEXTAREA") return;
  ({{"1": "left", "2": "tie", "3": "right"}})[e.key] && pick(({{"1": "left", "2": "tie", "3": "right"}})[e.key]);
}});
document.getElementById("dl").onclick = () => {{
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(results, null, 2)], {{ type: "application/json" }}));
  a.download = "ab-results.json"; a.click();
}};
show();
</script></body></html>
"""


def build_ab_page(pairs: list[dict], out: Path, seed: int = 0) -> Path:
    """Writes the A/B page in a shuffled order; each source is put on the left as often as on the right."""
    rng = random.Random(seed)
    order = pairs[:]
    rng.shuffle(order)
    left_count: dict[str, int] = {}
    shown = []
    for pair in order:
        a, b = pair["a"], pair["b"]
        balance = left_count.get(a["name"], 0) - left_count.get(b["name"], 0)
        left, right = (b, a) if balance > 0 or (balance == 0 and rng.random() < 0.5) else (a, b)
        left_count[left["name"]] = left_count.get(left["name"], 0) + 1
        left_count[right["name"]] = left_count.get(right["name"], 0) - 1
        shown.append({"prompt": pair["prompt"], "left": {**left, "page": _relative(Path(left["page"]), out.parent)},
                      "right": {**right, "page": _relative(Path(right["page"]), out.parent)}})  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_PAGE.format(pairs=json.dumps(shown), key=json.dumps(out.parent.name)))
    return out


def _relative(page: Path, base: Path) -> str:
    try:
        return page.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return page.resolve().as_uri()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build_ab_page(json.loads(args.pairs.read_text()), args.out, args.seed)


if __name__ == "__main__":
    main()
