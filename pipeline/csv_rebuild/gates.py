"""The gate numbers of a wave (PLAN.md, "Gates"), from the candidate rows, the judge files and the logs. Code only.

Writes <rebuild>/gates-<wave>.json and prints it. Gate 5 (the lead's blind check) is filled from the review page's
export when given (--lead lead-<wave>.json), else left pending.

  python3 -m pipeline.csv_rebuild.gates --rebuild $ITEMS_DATA/csv-rebuild --wave pilot [--since 2026-12-06T17:00]
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean

MISTRAL = ("m1", "m2", "m3", "m4")
FOLDERS = {"m1": "mistral-1", "m2": "mistral-2", "m3": "mistral-3", "m4": "mistral-4", "muse": "meta-1",
           "luna": "luna-1a,luna-1b,luna-1c"}  # fmt: skip
PRICE = {"mistral": (0.50, 1.50)}  # $ per million tokens in, out (live; batch is half)
LEDGER = Path.home() / ".cache" / "worlds" / "subs-ledger.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def by_id(path: Path) -> dict:
    return {r["id"]: r for r in read_jsonl(path)}


def share(flags: list[bool]) -> float | None:
    return round(sum(flags) / len(flags), 3) if flags else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", type=Path, required=True)
    parser.add_argument("--wave", required=True)
    parser.add_argument("--since", help="ISO time the wave started (UTC), for the usage-limit count in the ledger")
    parser.add_argument("--lead", type=Path, help="the lead's blind picks exported from the review page")
    args = parser.parse_args()
    R = args.rebuild
    ids = [p["id"] for p in read_jsonl(R / "prompts.jsonl") if p.get("wave") == args.wave]
    cands = {k: {r["id"]: r for f in v.split(",") for r in read_jsonl(R / "cand" / f / "rows.jsonl")} for k, v in FOLDERS.items()}
    opus, single, luna = by_id(R / "judge-opus.jsonl"), by_id(R / "judge-opus-single.jsonl"), by_id(R / "judge-luna.jsonl")
    final = by_id(R / "final.jsonl")
    merged = dict(opus)  # a second review (all candidates of a weak prompt in one call) replaces the first
    for later in sorted(R.glob("judge-opus-[0-9].jsonl")):
        merged.update(by_id(later))
    out: dict = {"wave": args.wave, "prompts": len(ids)}

    # counts per maker
    out["makers"] = {}
    for key, rows in cands.items():
        rows_w = [rows[i] for i in ids if i in rows]
        tokens_in = sum(r["tokens"]["input"] for r in rows_w)
        tokens_out = sum(r["tokens"]["output"] for r in rows_w)
        out["makers"][key] = {"rows": len(rows_w), "valid": sum(r["item"] is not None for r in rows_w),
                              "first_try_passed": sum(bool(r.get("first_try_passed")) for r in rows_w),
                              "tokens_in": tokens_in, "tokens_out": tokens_out,
                              "model": rows_w[0]["teacher"]["model"] if rows_w else None}  # fmt: skip
    m_rows = [cands[k][i] for k in MISTRAL for i in ids if i in cands[k]]
    api_rows = [r for r in m_rows if r["teacher"]["provider"] == "mistral"]  # Vibe rows are on the Pro login
    m_in, m_out = sum(r["tokens"]["input"] for r in api_rows), sum(r["tokens"]["output"] for r in api_rows)
    m_cost = (m_in * PRICE["mistral"][0] + m_out * PRICE["mistral"][1]) / 1e6

    # 1. valid
    valid_n = [sum(bool((cands[k].get(i) or {}).get("item")) for k in cands) for i in ids]
    g1 = {"mistral_first_try_pass": share([bool(r.get("first_try_passed")) for r in m_rows]),
          "prompts_with_2_valid": share([n >= 2 for n in valid_n])}  # fmt: skip
    g1["pass"] = (g1["mistral_first_try_pass"] or 0) >= 0.85 and (g1["prompts_with_2_valid"] or 0) >= 0.95

    # 2. quality (Opus all-in-one scores); a Mistral try with no valid item counts as 1
    def score(i: str, key: str) -> int | None:
        return ((opus.get(i) or {}).get("verdicts") or {}).get(key, {}).get("score")

    judged = [i for i in ids if i in opus]
    best_m = [max((score(i, k) or 1) for k in MISTRAL) for i in judged]
    first_m = [score(i, "m1") or 1 for i in judged]
    two_m = [max(score(i, "m1") or 1, score(i, "m2") or 1) for i in judged]
    three_m = [max(score(i, k) or 1 for k in ("m1", "m2", "m3")) for i in judged]
    g2 = {"judged_prompts": len(judged), "mean_best_mistral_of_4": round(mean(best_m), 2) if best_m else None,
          "mean_best_mistral_of_2": round(mean(two_m), 2) if two_m else None,
          "mean_best_mistral_of_3": round(mean(three_m), 2) if three_m else None,
          "mean_first_mistral": round(mean(first_m), 2) if first_m else None}  # fmt: skip
    g2["lift_4_over_1"] = round(g2["mean_best_mistral_of_4"] - g2["mean_first_mistral"], 2) if best_m else None
    g2["pass"] = bool(best_m) and g2["mean_best_mistral_of_4"] >= 3.5 and g2["lift_4_over_1"] >= 0.4

    # 3. spread (best over all makers)
    best_all = [max(v["score"] for v in merged[i]["verdicts"].values()) for i in judged]
    g3 = {"share_best_4_or_5": share([s >= 4 for s in best_all]), "share_nothing_above_2": share([s <= 2 for s in best_all]),
          "mean_best_all_makers": round(mean(best_all), 2) if best_all else None}  # fmt: skip
    g3["pass"] = (g3["share_best_4_or_5"] or 0) >= 0.55
    g3["stop"] = (g3["share_nothing_above_2"] or 0) > 0.35

    # 4. judge checks
    near_single, near_luna = [], []
    for i in judged:
        keep = opus[i].get("best_by_judge")
        s = (single.get(i) or {}).get("verdicts") or {}
        if keep and keep in s:
            near_single.append(s[keep]["score"] >= max(v["score"] for v in s.values()) - 1)
        pick = (final.get(i) or {}).get("candidate")
        lv = (luna.get(i) or {}).get("verdicts") or {}
        if pick and pick in lv:
            near_luna.append(lv[pick]["score"] >= max(v["score"] for v in lv.values()) - 1)
    agree_luna_best = [(final.get(i) or {}).get("candidate") == (luna.get(i) or {}).get("best_by_judge")
                       for i in judged if i in luna]  # fmt: skip
    g4 = {"keep_within_1_of_single_best": share(near_single), "single_checked": len(near_single),
          "luna_pick_within_1_of_luna_best": share(near_luna), "luna_checked": len(near_luna),
          "luna_same_pick": share(agree_luna_best)}  # fmt: skip
    g4["pass"] = (g4["keep_within_1_of_single_best"] or 0) >= 0.9 and (g4["luna_pick_within_1_of_luna_best"] or 0) >= 0.8
    if not near_single and not near_luna:  # the judge checks run in the pilot only (PLAN.md)
        g4 = {"checked_in": "pilot only", "pass": None}

    # 5. the lead
    g5 = {"pending": True}
    if args.lead and args.lead.exists():
        lead = json.loads(args.lead.read_text())
        same = [x["lead_pick"] == x["opus_pick"] or x.get("as_good") for x in lead["picks"]]
        beats = [x.get("new_beats_old") for x in lead["picks"] if x.get("new_beats_old") is not None]
        g5 = {"checked": len(same), "opus_pick_ok": sum(same), "new_beats_old": sum(beats)}
        g5["pass"] = g5["opus_pick_ok"] >= 15 and g5["new_beats_old"] >= 16

    # 6. cost and speed
    logs = " ".join(p.read_text() for p in (R / "logs").glob(f"*.{args.wave}.out"))
    since = args.since or ""
    limited = [e for e in read_jsonl(LEDGER) if e.get("status") == "limited" and e["at"] >= since]
    opus_secs = [r["seconds"] for r in opus.values() if r["id"] in ids]
    single_secs = [s for r in single.values() if r["id"] in ids for s in r.get("seconds_per_call", [])]
    calls = sum(r.get("maker_calls") or 1 for k in cands for r in cands[k].values() if r["id"] in ids)
    # Vibe stopping at its one-turn limit (it tried a tool) is not a rate-limit storm: such prompts are asked again
    turn_limit = len(re.findall(r": ERROR .*turn_limit", logs))
    errors = len(re.findall(r": ERROR ", logs)) - turn_limit
    vibe_rows = [r for r in m_rows if r["teacher"]["provider"] == "vibe"]
    g6 = {"mistral_items": len(m_rows), "via_vibe": len(vibe_rows), "via_api": len(api_rows),
          "api_tokens_in": m_in, "api_tokens_out": m_out, "api_dollars_live": round(m_cost, 3),
          "api_cents_per_item": round(100 * m_cost / len(api_rows), 2) if api_rows else None,
          "maker_errors_in_logs": errors, "vibe_turn_limit_retries": turn_limit, "http_429_in_logs": logs.count("HTTP 429"),
          "claude_codex_limit_events": sum(e["tool"] in ("claude", "codex") for e in limited),
          "vibe_limit_events": sum(e["tool"] == "vibe" for e in limited),
          "opus_calls": len(opus_secs), "opus_seconds_per_call": round(mean(opus_secs), 1) if opus_secs else None,
          "opus_single_calls": len(single_secs),
          "opus_single_seconds_per_call": round(mean(single_secs), 1) if single_secs else None}  # fmt: skip
    # pass: API items under 1.6 cents, no error storm (5% of maker calls), no usage limit on Claude or Codex.
    # A Vibe limit does not fail it: the rest falls back to the API (the lead, Dec 6).
    g6["pass"] = ((g6["api_cents_per_item"] or 0) < 1.6 and errors + g6["http_429_in_logs"] <= 0.05 * max(1, calls)
                  and not g6["claude_codex_limit_events"])  # fmt: skip

    final_w = [final[i] for i in ids if i in final]
    out["picks"] = {"picked": len(final_w), "train_rows": sum(r["train"] for r in final_w),
                    "kept_by": {k: sum(r["candidate"] == k for r in final_w) for k in {**FOLDERS, **{r["candidate"]: 1 for r in final_w}}},
                    "kept_by_model": dict(Counter(r["teacher"]["model"] for r in final_w)),
                    "ties": sum(r["pick"]["tie"] for r in final_w)}  # fmt: skip
    out["weak"] = sum(r["judge"]["score"] <= 3 for r in final_w)
    pairs = [p for p in read_jsonl(R / "pairs.jsonl") if p["id"] in ids]
    out["pairs"] = {"pairs": len(pairs), "clear": sum(p["clear"] for p in pairs)}
    out["gates"] = {"1_valid": g1, "2_quality": g2, "3_spread": g3, "4_judge": g4, "5_lead": g5, "6_cost_speed": g6}
    (R / f"gates-{args.wave}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
