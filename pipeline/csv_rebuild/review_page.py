"""The local review page of a wave: <rebuild>/<wave>.html. Gate numbers on top; per prompt the old CSV item (drawn
from $ITEMS_DATA/csv-clean when it passed the checker), every candidate in the order Opus saw it with its scores and
issues, and the pick. A "blind check" switch hides makers, scores and picks for the lead's gate 5 (first 20 prompts)
and exports the answers as JSON (save as lead-<wave>.json, then gates.py --lead).

Run from the repo root:
  uv run -q --no-project --python 3.12 --with numpy python -m pipeline.csv_rebuild.review_page --rebuild $ITEMS_DATA/csv-rebuild --wave pilot
"""

import argparse
import html
import json
from pathlib import Path

from worlds.items.lowpoly import build_lowpoly
from worlds.items.render import render_sheet

from pipeline.paths import DATA

FOLDERS = {"m1": "mistral-1", "m2": "mistral-2", "m3": "mistral-3", "m4": "mistral-4", "muse": "meta-1",
           "luna": "luna-1a,luna-1b,luna-1c"}  # fmt: skip
FIX = {k: k for k in ("fix-vibe", "fix-mistral", "fix-meta", "fix-codex")}  # revised items, after the fix pass
NAMES = {"mistral-large-4-0": "Mistral Large 4", "muse-spark-1.3": "Muse Spark 1.3", "gpt-6-luna": "GPT-6 Luna"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def by_id(path: Path) -> dict:
    return {r["id"]: r for r in read_jsonl(path)}


def gate_table(gates: dict) -> str:
    rows = []
    for name, g in gates.get("gates", {}).items():
        state = "pending" if g.get("pending") else ("n/a" if g.get("pass") is None else "pass" if g["pass"] else "fail")
        nums = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in g.items() if k not in ("pass", "pending", "stop"))
        rows.append(f"<tr><td>{html.escape(name.replace('_', ' '))}</td><td class='{state}'>{state}</td><td>{html.escape(nums)}</td></tr>")
    return "<table class='gates'>" + "".join(rows) + "</table>"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", type=Path, required=True)
    parser.add_argument("--wave", required=True)
    parser.add_argument("--old", type=Path, default=DATA / "csv-clean" / "items.jsonl")
    args = parser.parse_args()
    R = args.rebuild
    prompts = [p for p in read_jsonl(R / "prompts.jsonl") if p.get("wave") == args.wave]
    cands = {k: {r["id"]: r for f in v.split(",") for r in read_jsonl(R / "cand" / f / "rows.jsonl")}
             for k, v in {**FOLDERS, **FIX}.items()}  # fmt: skip
    opus, single, luna = by_id(R / "judge-opus.jsonl"), by_id(R / "judge-opus-single.jsonl"), by_id(R / "judge-luna.jsonl")
    final, old = by_id(R / "final.jsonl"), by_id(args.old)
    for later in sorted(R.glob("judge-opus-[0-9].jsonl")):  # a second review of all candidates replaces the first
        opus.update(by_id(later))
    gates_path = R / f"gates-{args.wave}.json"
    gates = json.loads(gates_path.read_text()) if gates_path.exists() else {}
    data = []
    for n, p in enumerate(prompts, 1):
        o = opus.get(p["id"]) or {}
        old_sheet = None
        if (old.get(p["id"]) or {}).get("item"):
            old_sheet = f"sheets/{p['id']}.csv-old.png"
            if not (R / old_sheet).exists():
                (R / old_sheet).write_bytes(render_sheet(build_lowpoly(old[p["id"]]["item"])))
        order = o.get("order") or [k for k in FOLDERS if (cands[k].get(p["id"]) or {}).get("item")]
        shown = []
        for key in order:
            row = cands[key][p["id"]]
            v = (o.get("verdicts") or {}).get(key) or {}
            shown.append({"key": key, "label": v.get("label", "?"), "maker": NAMES.get(row["teacher"]["model"], row["teacher"]["model"]) + (" via Vibe" if row["teacher"]["provider"] == "vibe" else "") + (" (revised)" if key in FIX else ""),
                          "sheet": f"sheets/{p['id']}.{key}.png", "score": v.get("score"), "looks_like": v.get("looks_like", ""),
                          "problems": v.get("problems", []),
                          "single": ((single.get(p["id"]) or {}).get("verdicts") or {}).get(key, {}).get("score"),
                          "luna": ((luna.get(p["id"]) or {}).get("verdicts") or {}).get(key, {}).get("score")})  # fmt: skip
        failed = [k for k in FOLDERS if p["id"] in cands[k] and not cands[k][p["id"]].get("item")]
        missing = [k for k in FOLDERS if p["id"] not in cands[k]]
        f = final.get(p["id"]) or {}
        data.append({"n": n, "id": p["id"], "text": p["text"], "grid": p["grid"], "flags": p.get("flags", []),
                     "old": old_sheet, "cands": shown, "failed": failed, "missing": missing, "pick": f.get("candidate"),
                     "opus_keep": o.get("best_by_judge"), "train": f.get("train"), "seconds": o.get("seconds")})  # fmt: skip
    page = PAGE.replace("{{TITLE}}", f"CSV rebuild, {args.wave}").replace("{{GATES}}", gate_table(gates))
    page = page.replace("{{SUMMARY}}", html.escape(json.dumps({k: gates.get(k) for k in ("prompts", "picks", "pairs")})))
    page = page.replace("{{DATA}}", json.dumps(data).replace("</", "<\\/")).replace("{{WAVE}}", args.wave)
    (R / f"{args.wave}.html").write_text(page)
    print(f"wrote {R / (args.wave + '.html')} with {len(data)} prompts")


PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CSV rebuild review</title><style>
:root{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e3e2dc;--pick:#2f7d4f;--bad:#b3412f;--hi:#fff6d6}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#a3a29c;--card:#1f1f1d;--line:#34332f;--pick:#5fc58a;--bad:#ef7b67;--hi:#3a3420}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;margin:0;padding:16px;max-width:1500px}
h1{font-size:20px;margin:0 0 8px} .mut{color:var(--mut)} table.gates{border-collapse:collapse;margin:8px 0 16px;font-size:13px}
.gates td{border:1px solid var(--line);padding:4px 8px;vertical-align:top} .pass{color:var(--pick);font-weight:600} .fail{color:var(--bad);font-weight:600} .pending{color:var(--mut)}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:12px 0}
.row{display:flex;flex-wrap:wrap;gap:10px} .c{width:230px;border:2px solid transparent;border-radius:6px;padding:4px}
.c img{width:100%;border-radius:4px;background:#ddd} .c.pick{border-color:var(--pick);background:var(--hi)}
.score{font-weight:700} ul{margin:2px 0 0 16px;padding:0} .bar{position:sticky;top:0;background:var(--bg);padding:6px 0;z-index:2;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
body.blind .info{display:none} body.blind .c.pick{border-color:transparent;background:none} .ask{display:none} body.blind .ask{display:block}
body.blind .card.later{display:none} button{font:inherit;padding:4px 10px}
</style></head><body>
<h1>{{TITLE}}</h1><div class="mut">Candidates in the order the judge saw them. Scores: Opus all-in-one (Opus one-picture, Luna). Opus words are shown here only, never sent to a maker.</div>
{{GATES}}<div class="mut">{{SUMMARY}}</div>
<div class="bar"><label><input type="checkbox" id="blind"> Blind check (gate 5, first 20 prompts)</label><button id="export" class="ask">Copy my answers (JSON)</button><span id="msg" class="mut"></span></div>
<div id="list"></div>
<script>
const D={{DATA}}, WAVE="{{WAVE}}", KEY="csvrebuild-lead-"+WAVE;
let A={}; try{A=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){}}
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
let BLIND=false;
function rng(seed){let h=2166136261;for(const ch of seed){h=Math.imul(h^ch.charCodeAt(0),16777619)}
  return()=>{h=(h+0x6D2B79F5)|0;let t=Math.imul(h^(h>>>15),1|h);t=(t+Math.imul(t^(t>>>7),61|t))^t;return((t^(t>>>14))>>>0)/4294967296}}
function shuffled(p){const a=p.cands.slice(),r=rng("blind:"+p.id);for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function card(p){
  // blind check: cards in a seeded order per prompt (stable across reloads) and named by position, so neither the
  // judge's order nor a fixed slot can steer the lead; answers are still stored as candidate keys
  const order=BLIND?shuffled(p):p.cands, name=c=>BLIND?"#"+(order.indexOf(c)+1):c.label;
  const cs=order.map(c=>`<div class="c ${c.key===p.pick?"pick":""}"><img loading="lazy" src="${c.sheet}" alt="">
   <div><b>${esc(name(c))}</b> <span class="info">${esc(c.maker)} (${c.key}) <span class="score">${c.score??"-"}</span> <span class="mut">(${c.single??"-"}, ${c.luna??"-"})</span>${c.key===p.pick?" <b>kept</b>":""}</span></div>
   <div class="info mut">${esc(c.looks_like)}</div><ul class="info">${c.problems.map(x=>"<li>"+esc(x)+"</li>").join("")}</ul>
   <label class="ask"><input type="radio" name="k${p.id}" value="${c.key}" ${A[p.id]?.lead_pick===c.key?"checked":""}> keep this</label></div>`).join("");
  const old=p.old?`<div class="c"><img loading="lazy" src="${p.old}" alt=""><div class="info"><b>old CSV item</b></div></div>`:`<div class="c info mut">old CSV item: none (failed the checker)</div>`;
  const pk=p.cands.find(c=>c.key===p.pick);
  const q2=pk&&p.old?`<div class="ask q2" style="display:${A[p.id]?.lead_pick?"block":"none"}">Opus kept <b>${esc(name(pk))}</b>.
   <span class="asg" style="display:${A[p.id]?.lead_pick&&A[p.id].lead_pick!==p.pick?"inline":"none"}">Is ${esc(name(pk))} as good as yours? <label><input type="radio" name="g${p.id}" value="1" ${A[p.id]?.as_good===true?"checked":""}>yes</label> <label><input type="radio" name="g${p.id}" value="0" ${A[p.id]?.as_good===false?"checked":""}>no</label></span>
   <br>Kept item vs old CSV item: <label><input type="radio" name="o${p.id}" value="1" ${A[p.id]?.new_beats_old===true?"checked":""}>${esc(name(pk))} is better</label> <label><input type="radio" name="o${p.id}" value="0" ${A[p.id]?.new_beats_old===false?"checked":""}>old is as good or better</label></div>`:"";
  return `<div class="card ${p.n>20?"later":""}" data-id="${p.id}"><div><b>${p.n}. ${esc(p.text)}</b> <span class="mut">grid ${p.grid}${p.flags.length?", "+esc(p.flags.join(", ")):""}, ${esc(p.id)}</span>
   <span class="info mut">${p.train===false?", not for training":""}${p.seconds?", judge "+p.seconds+" s":""}${p.failed.length?", failed checker: "+p.failed.join(" "):""}${p.missing.length?", no row: "+p.missing.join(" "):""}</span></div>
   <div class="row" style="margin-top:6px">${old}${cs}</div>${q2}</div>`;
}
function draw(){document.getElementById("list").innerHTML=D.map(card).join("")}
draw();
document.getElementById("blind").onchange=e=>{BLIND=e.target.checked;document.body.classList.toggle("blind",BLIND);draw()};
document.getElementById("list").addEventListener("change",e=>{
  const el=e.target, cardEl=el.closest(".card"), id=cardEl.dataset.id, p=D.find(x=>x.id===id); A[id]=A[id]||{};
  if(el.name==="k"+id){A[id].lead_pick=el.value; const q=cardEl.querySelector(".q2"); if(q){q.style.display="block"; q.querySelector(".asg").style.display=el.value!==p.pick?"inline":"none"}}
  if(el.name==="g"+id)A[id].as_good=el.value==="1";
  if(el.name==="o"+id)A[id].new_beats_old=el.value==="1";
  save();
});
document.getElementById("export").onclick=()=>{
  const picks=D.filter(p=>p.n<=20&&A[p.id]?.lead_pick).map(p=>({id:p.id,lead_pick:A[p.id].lead_pick,opus_pick:p.pick,as_good:A[p.id].as_good??null,new_beats_old:A[p.id].new_beats_old??null}));
  const t=JSON.stringify({wave:WAVE,picks},null,1);
  (navigator.clipboard?navigator.clipboard.writeText(t):Promise.reject()).then(()=>msg.textContent=picks.length+" answers copied: save as lead-"+WAVE+".json",()=>{msg.textContent="copy failed; answers printed to the console";console.log(t)});
};
</script></body></html>"""

if __name__ == "__main__":
    main()
