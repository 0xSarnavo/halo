"""A blind ranking page: every set's world for a prompt side by side, ranked best to worst, revealed after each round.

Cards show a picture of each world under a shuffled letter; a card opens its live 3D page. The judge clicks
cards from best to worst, writes a line on what they liked, then "Submit & reveal" names each card's set.
Results stay in the page and download as JSON.

    python -m worlds.eval.rank --rounds rounds.json --out /tmp/rank/index.html

`rounds.json` is a list of {"prompt", "entries": [{"name", "page", "image"}]} with paths to pages and pictures.
"""

import argparse
import json
import random
from pathlib import Path

_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Blind ranking</title>
<style>
:root{{--bg:#16181c;--card:#20232a;--fg:#eceae6;--muted:#9a9a9a;--accent:#e0a050;--good:#7fc17f}}
body{{margin:0;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}}
header{{position:sticky;top:0;background:var(--bg);padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:2;border-bottom:1px solid #2c2f36}}
#prompt{{font-size:16px;flex:1 1 380px}} .muted{{color:var(--muted)}}
main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:10px;padding:12px 16px}}
.card{{background:var(--card);border:2px solid transparent;border-radius:8px;overflow:hidden;cursor:pointer;position:relative}}
.card img{{width:100%;aspect-ratio:4/5;object-fit:contain;display:block;background:#1b1e2e}}
.card .bar{{display:flex;justify-content:space-between;align-items:center;padding:6px 8px}}
.card.ranked{{border-color:var(--accent)}} .rank{{font-weight:700;color:var(--accent);font-size:18px}}
.card .who{{display:none;color:var(--good);font-size:13px}} .card.revealed .who{{display:flex}}
.open{{background:none;border:1px solid #444;color:var(--fg);border-radius:4px;padding:2px 8px;cursor:pointer}}
footer{{display:flex;gap:10px;align-items:center;padding:8px 16px 20px;flex-wrap:wrap}}
button.main{{background:#2a2d33;color:var(--fg);border:1px solid #555;border-radius:6px;padding:9px 16px;font-size:14px;cursor:pointer}}
button.main:hover{{border-color:var(--accent)}} input{{flex:1 1 360px;background:#202328;color:var(--fg);border:1px solid #444;border-radius:6px;padding:9px}}
#questions{{display:none;padding:4px 16px 4px}} .q{{margin:10px 0}} .q b{{display:block;margin-bottom:6px}}
.chip{{display:inline-block;background:#2a2d33;border:1px solid #444;border-radius:16px;padding:6px 12px;margin:3px;cursor:pointer;user-select:none}}
.chip.on{{background:var(--accent);color:#1b1b1b;border-color:var(--accent)}}
#viewer{{position:fixed;inset:0;background:#000e;display:none;z-index:5}}
#viewer iframe{{position:absolute;top:56px;left:2vw;width:96vw;height:calc(100vh - 70px);border:0;border-radius:8px}}
#vbar{{position:absolute;top:8px;left:2vw;right:2vw;display:flex;gap:8px;align-items:center}} #vtitle{{flex:1;font-size:16px}}
</style></head><body>
<header><input id="judge" placeholder="Your name" style="flex:0 0 140px"><b id="count"></b><span id="prompt"></span><span class="muted" id="hint">Click cards from best to worst. Click a ranked card again to unselect it.</span>
<button class="main" id="dl">Download results</button></header>
<main id="grid"></main>
<section id="questions"></section>
<footer><button class="main" id="undo">Undo</button><button class="main" id="reset">Reset</button>
<input id="note" placeholder="One line: what you liked or didn't (optional)">
<button class="main" id="go">Submit &amp; reveal</button></footer>
<div id="viewer"><div id="vbar"><b id="vtitle"></b><span class="muted">drag: rotate · scroll: zoom · right-drag: pan</span>
<button class="main" id="vprev">← Prev</button><button class="main" id="vnext">Next →</button>
<button class="main" id="vrank">Rank this next</button><button class="main" id="close">Close (Esc)</button></div>
<iframe id="frame"></iframe></div>
<script>
const ROUNDS = {rounds};
const GENERAL = [
  {{ id: "best_why", text: "What made #1 the best? (tap any)", multi: true,
     options: ["Layout", "Full and lush", "Matches the prompt", "Real sizes", "Light and colours", "Nice shapes", "Cosy mood"] }},
  {{ id: "worst_why", text: "What was wrong with the worst one? (tap any)", multi: true,
     options: ["Too empty", "Too cluttered", "Things missing", "Wrong sizes", "Overlapping or floating", "Ugly boxes", "Odd layout", "Bad light"] }},
];
const BY_TYPE = {{
  forest: [{{ id: "trees_amount", text: "Trees across these worlds:", options: ["Too few", "About right", "Too many"] }},
           {{ id: "trees_pattern", text: "Tree groups:", options: ["Clumped nicely", "Too even", "Messy"] }}],
  mountain_lake: [{{ id: "trees_amount", text: "Trees across these worlds:", options: ["Too few", "About right", "Too many"] }},
                  {{ id: "water_shore", text: "Water and shore look right?", options: ["Yes", "Somewhat", "No"] }}],
  room: [{{ id: "furniture", text: "Furniture arranged well (in the good ones)?", options: ["Yes", "Somewhat", "No"] }}],
  street: [{{ id: "real_street", text: "Do they look like real streets?", options: ["Yes", "Somewhat", "No"] }}],
  desert: [{{ id: "desert_fill", text: "The deserts were mostly:", options: ["Too empty", "About right", "Too busy"] }}],
  beach: [{{ id: "beach_zones", text: "Sand, water and beach things look right?", options: ["Yes", "Somewhat", "No"] }}],
}};
const FINAL = [{{ id: "train_ready", text: "Would #1 be good training data as it is?", options: ["Yes", "Almost", "No"] }}];
let answers = {{}};
function drawQuestions(round) {{
  const box = $("questions");
  const ranked = order.length >= round.entries.length - 1;
  box.style.display = ranked && !revealed ? "block" : "none";
  if (!ranked || revealed) return;
  const qs = [...GENERAL, ...(BY_TYPE[round.world_type] || []), ...FINAL];
  box.innerHTML = qs.map((q) => `<div class="q"><b>${{q.text}}</b>${{q.options.map((o) =>
    `<span class="chip${{(answers[q.id] || []).includes(o) ? " on" : ""}}" data-q="${{q.id}}" data-o="${{o}}" data-multi="${{!!q.multi}}">${{o}}</span>`).join("")}}</div>`).join("");
  box.querySelectorAll(".chip").forEach((chip) => chip.onclick = () => {{
    const id = chip.dataset.q, opt = chip.dataset.o, multi = chip.dataset.multi === "true";
    const cur = answers[id] || [];
    answers[id] = cur.includes(opt) ? cur.filter((x) => x !== opt) : (multi ? [...cur, opt] : [opt]);
    drawQuestions(round);
  }});
}}
const KEY = "rank-results-" + {key};
let results = []; try {{ results = JSON.parse(localStorage.getItem(KEY) || "[]"); }} catch (e) {{}}
let r = results.length, order = [], revealed = false, roundStarted = new Date();
const VERSION = {version};
try {{ document.getElementById("judge").value = localStorage.getItem("rank-judge") || ""; }} catch (e) {{}}
document.getElementById("judge").oninput = (e) => {{ try {{ localStorage.setItem("rank-judge", e.target.value.trim()); }} catch (err) {{}} }};
const $ = (id) => document.getElementById(id);
function draw() {{
  if (r >= ROUNDS.length) {{ $("prompt").textContent = "All done. Download the results."; $("grid").innerHTML = ""; return; }}
  const round = ROUNDS[r];
  $("count").textContent = "Round " + (r + 1) + " / " + ROUNDS.length;
  $("prompt").textContent = round.prompt;
  $("go").textContent = revealed ? "Next prompt" : "Submit & reveal";
  $("grid").innerHTML = "";
  round.entries.forEach((e, i) => {{
    const c = document.createElement("div");
    const pos = order.indexOf(i);
    c.className = "card" + (pos >= 0 ? " ranked" : "") + (revealed ? " revealed" : "");
    c.innerHTML = `<img src="${{e.image}}" alt="world ${{e.letter}}"><div class="bar"><b>${{e.letter}}</b>
      <span class="rank">${{pos >= 0 ? "#" + (pos + 1) : ""}}</span><button class="open">3D 🔍</button></div>
      <div class="bar who">${{e.name}}</div>`;
    c.onclick = (ev) => {{
      if (ev.target.classList.contains("open")) {{ openViewer(i); return; }}
      if (revealed) return;
      if (order.includes(i)) {{ order = order.filter((x) => x !== i); }} else {{ order.push(i); }}
      draw();
    }};
    $("grid").appendChild(c);
  }});
  drawQuestions(round);
}}
let viewing = -1;
function openViewer(i) {{
  const entries = ROUNDS[r].entries;
  viewing = (i + entries.length) % entries.length;
  const e = entries[viewing], pos = order.indexOf(viewing);
  $("frame").src = e.page;
  $("vtitle").textContent = "World " + e.letter + (pos >= 0 ? "  (ranked #" + (pos + 1) + ")" : "") + (revealed ? "  " + e.name : "");
  $("vrank").disabled = revealed || pos >= 0;
  $("vrank").textContent = pos >= 0 ? "Ranked #" + (pos + 1) : "Rank this next (#" + (order.length + 1) + ")";
  $("viewer").style.display = "block";
}}
function closeViewer() {{ $("viewer").style.display = "none"; $("frame").src = "about:blank"; viewing = -1; draw(); }}
$("close").onclick = closeViewer;
$("vprev").onclick = () => openViewer(viewing - 1);
$("vnext").onclick = () => openViewer(viewing + 1);
$("vrank").onclick = () => {{ if (!revealed && !order.includes(viewing)) {{ order.push(viewing); openViewer(viewing); }} }};
document.addEventListener("keydown", (ev) => {{
  if (viewing < 0) return;
  if (ev.key === "Escape") closeViewer();
  if (ev.key === "ArrowLeft") openViewer(viewing - 1);
  if (ev.key === "ArrowRight") openViewer(viewing + 1);
}});
$("undo").onclick = () => {{ if (!revealed) {{ order.pop(); draw(); }} }};
$("reset").onclick = () => {{ if (!revealed) {{ order = []; draw(); }} }};
$("go").onclick = () => {{
  const round = ROUNDS[r];
  if (!revealed) {{
    if (!$("judge").value.trim()) {{ alertless("Type your name at the top first."); $("judge").focus(); return; }}
    if (order.length < round.entries.length - 1) {{ alertless("Rank every card first (the last one can stay)."); return; }}
    const ranking = order.map((i) => round.entries[i].name);
    round.entries.forEach((e, i) => {{ if (!order.includes(i)) ranking.push(e.name); }});
    const now = new Date();
    results.push({{ judge: $("judge").value.trim(), page_version: VERSION, round: r + 1, prompt: round.prompt,
                    world_type: round.world_type, ranking, answers, note: $("note").value,
                    started_at: roundStarted.toISOString(), submitted_at: now.toISOString(),
                    seconds: Math.round((now - roundStarted) / 1000) }});
    try {{ localStorage.setItem(KEY, JSON.stringify(results)); }} catch (e) {{}}
    revealed = true; draw();
  }} else {{
    r++; order = []; answers = {{}}; revealed = false; roundStarted = new Date(); $("note").value = ""; draw(); window.scrollTo(0, 0);
  }}
}};
function alertless(text) {{ $("hint").textContent = text; $("hint").style.color = "var(--accent)"; }}
$("dl").onclick = () => {{
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(results, null, 2)], {{ type: "application/json" }}));
  const who = ($("judge").value.trim() || "anonymous").toLowerCase().replace(/[^a-z0-9]+/g, "-");
  const stamp = new Date().toISOString().slice(0, 16).replace("T", "-").replace(":", "");
  a.download = `rank-results-${{who}}-${{stamp}}.json`; a.click();
}};
draw();
</script></body></html>
"""


def build_rank_page(rounds: list[dict], out: Path, seed: int = 0, key: str | None = None) -> Path:
    """Writes the ranking page; each round's cards are shuffled and lettered, paths made relative to the page."""
    rng = random.Random(seed)
    shown = []
    for round_ in rounds:
        entries = round_["entries"][:]
        rng.shuffle(entries)
        shown.append({
            "prompt": round_["prompt"],
            "world_type": round_.get("world_type", ""),
            "entries": [
                {"name": e["name"], "letter": chr(65 + i), "page": _relative(Path(e["page"]), out.parent),
                 "image": _relative(Path(e["image"]), out.parent)}
                for i, e in enumerate(entries)
            ],
        })  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    version = json.dumps(f"{key or out.parent.name}-seed{seed}")
    out.write_text(_PAGE.format(rounds=json.dumps(shown), key=json.dumps(key or out.parent.name), version=version))
    return out


def _relative(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_uri()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build_rank_page(json.loads(args.rounds.read_text()), args.out, args.seed)


if __name__ == "__main__":
    main()
