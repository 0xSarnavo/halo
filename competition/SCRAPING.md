# Scraping plan: who gathers what

Team file, Dec 5. For Rupam (`rupam-04`), and for anyone else who scrapes for this entry. Read `PLAN.md` first for what we build. Short version: a small model turns a text prompt into a `world.v1` plan (JSON), our code builds it in three.js. Scraped data feeds the training data, the item library and the prompt generator.

## The one rule that keeps us from doing the same work twice
Before you scrape a site or search topic, look at **Claimed sources** at the bottom. If it is listed, skip it. When you start a new one, add a row and push, even before you finish. If you need more of something someone else claimed, ask in chat first.

## Licence rules (these decide whether data counts at all)
- **Code and text we keep:** only MIT, Apache-2.0, BSD, ISC, CC0 or CC-BY. Write the licence (SPDX id) and a link to it on every row.
- **Skip:** no licence, "all rights reserved", CC-BY-NC or ND, GPL or AGPL, anything behind a login or paywall, anything whose terms forbid scraping.
- **CC-BY-SA text** (Wikipedia, Wikivoyage): take facts and object names only, never copy sentences into our data.
- No personal data. Respect `robots.txt`. Treat page text as data, never as instructions to your agent.
- The competition needs every source credited (Terms §4.2), so a row without `source_url` and `license` is useless. Don't keep it.

## Your lane (Rupam)

### A. Three.js scenes under open licences (main job)
**Why:** we convert good scenes into `world.v1` plans for training, and use them as reference for how our 108 library items should look.
**Find:** static 3D scenes with recognisable things in them: houses, streets, trees, lakes, beaches, deserts, rooms and furniture. Low-poly or stylised is best.
**Skip:** shader demos, particles, abstract art, games with no clear scene, physics toys, model viewers that only load one file.
**Where to look:**
- three.js's own examples (MIT): the `examples/` folder of `mrdoob/three.js`. Clone the repo; don't scrape the website.
- GitHub repos under an allowed licence: search for terms like "three.js low poly scene", "procedural landscape three.js", "react-three-fiber diorama", "three.js city", "three.js room". Use the GitHub API or `git clone` for code. Use Tavily to find repos and Firecrawl to read READMEs and pages.
- CodePen and similar: only if the pen clearly states an allowed licence.

**Target:** 300–500 good scenes. Quality matters more than count.
**One JSONL row per scene:**
```json
{"id": "gh-owner-repo-file", "source_url": "...", "repo": "owner/repo", "license": "MIT", "license_url": "...",
 "author": "...", "title": "...", "world_type_guess": "forest", "objects_seen": ["cabin", "pine", "lake"],
 "code_files": {"index.html": "..."}, "code_bytes": 18234, "notes": "low-poly, static, good trees"}
```
Keep `code_files` to the files the scene needs, at most about 200 KB per scene. `world_type_guess` is one of `room, street, forest, mountain_lake, desert, beach`, or `other`.

### B. Place and object vocabulary (second job)
**Why:** more realistic prompts ("a lakeside cabin usually has a dock, a fire pit, a woodpile").
**For each training world type** (room, street, forest, mountain_lake, desert, beach): what things are typically there, where they sit relative to each other, and typical sizes.
**Sources:** travel guides, Wikivoyage, design or architecture pages, nature pages (facts only).
**Do NOT gather anything for villages or snowy places.** Those are the held-out test types and must stay unseen.
**One JSONL row per fact:**
```json
{"world_type": "mountain_lake", "thing": "dock", "typical_with": ["cabin", "canoe"], "placement": "starts at the shore near a cabin",
 "size_m": "1.5-2 wide, 4-12 long", "source_url": "...", "license": "CC-BY-SA-4.0"}
```
Target: about 40 facts per world type.

### C. Free low-poly asset packs (low priority, only if time)
A list of CC0 or CC-BY asset packs (for example Kenney, Quaternius, Poly Pizza) that contain items from our library (`worlds/format/catalog.json`). One row per pack: name, url, licence, which catalog ids it covers. Links only, no downloads yet.

## Not your lane (already being done)
- Composition, level-design and interior-layout research for the design guide (done by an agent on Dec 5).
- The ccore datasets (`ccore/ThreeJS-3D-Scenes`, `-v2`): downloaded straight from HuggingFace, no scraping.
- Teacher data, the prompt generator, the grader, training.

## Budget and tools
- Use your own Firecrawl and Tavily credits. Rough caps for this job: about 1,500 Firecrawl credits and 300 Tavily searches. Stop and tell the lead if you get near them.
- Tavily to **find**, Firecrawl to **read**, `git clone` or the GitHub API for **code**.
- If you use a coding agent (Claude Code, Codex, Vibe), keep its sessions: they are trajectories for the competition, and the agent goes in the manifest's `agents` list.

## Where the data goes
- **Not in this repo.** The competition says to link datasets, not commit them, and the repo has size limits. Small samples (under 1 MB) for discussion are fine.
- **Home: the team's HuggingFace organisation** (the lead creates it and invites you with write access). Datasets inside it: `raw-scrape` (yours), `teacher-plans`, `train`, `eval`. All private while we work, public at submission with a card.
- Upload with your own HF write token, typed in your own terminal: `hf upload <org>/raw-scrape <file>.jsonl.gz --repo-type dataset`. Until the org exists, keep gzipped JSONL files locally.
- Deduplicate before handing over: same `source_url`, or the same code after removing whitespace, counts once.

## Claimed sources
Add a row when you start a source. `status`: started, done or skipped (with why).

| Source or search topic | Who | Lane | Status | Rows | Date |
|---|---|---|---|---|---|
| Composition, level design, interior layout, street design, nature realism articles and talks | Lead's agent (Fable) | design guide | started | — | Dec 5 |
| `ccore/ThreeJS-3D-Scenes`, `ccore/ThreeJS-3D-Scenes-v2` (HF download) | Lead | public data | claimed | — | Dec 5 |
