// Render the extracted dataset HTML scenes to thumbnail PNGs for the gallery's "Downloaded" tab.
// Input:  $ITEMS_DATA/ext/html.jsonl  (from ext_extract.py): {row_id, text, source, license, html}
// Output: $ITEMS_DATA/gallery/thumbs/ext-<hash>.png and $ITEMS_DATA/ext/pics.jsonl {row_id, text, source, license, thumb}
// Cap: GALLERY_EXT_RENDER_CAP (default 1200), sampled evenly over sources. Run with node; playwright
// comes from an existing install (NODE_PATH=/Users/sarnavo/Development/sarnavo.network/node_modules):
//   NODE_PATH=... node pipeline/gallery/ext_render.mjs
import { createHash } from "node:crypto";
import { writeFileSync, mkdirSync, existsSync, createReadStream } from "node:fs";
import { Buffer } from "node:buffer";
import { createInterface } from "node:readline";
import { createRequire } from "node:module";
const require = createRequire(process.env.PLAYWRIGHT_FROM || "/Users/sarnavo/Development/sarnavo.network/package.json");
const { chromium } = require("playwright");

const DATA = process.env.ITEMS_DATA || new URL("../../../runs/", import.meta.url).pathname;
const IN = `${DATA}/ext/html.jsonl`;
const PICS = `${DATA}/ext/pics.jsonl`;
const THUMBS = `${DATA}/gallery/thumbs`;
const CAP = parseInt(process.env.GALLERY_EXT_RENDER_CAP || "1200", 10);
const PAR = parseInt(process.env.GALLERY_EXT_PAR || "6", 10);
const SIZE = 400;

// stream the (large) jsonl; reservoir-sample per source so every dataset is represented
const bySource = new Map();
let n = 0;
for await (const line of createInterface({ input: createReadStream(IN) })) {
  if (!line.trim()) continue;
  const r = JSON.parse(line);
  if (!bySource.has(r.source)) bySource.set(r.source, []);
  const rs = bySource.get(r.source);
  n++;
  if (rs.length < CAP / bySource.size * 4) rs.push(r); // keep a bounded buffer per source
  else if (Math.random() < (CAP / bySource.size * 4) / (n / bySource.size)) rs[Math.floor(Math.random() * rs.length)] = r;
}
const todo = [...bySource.values()].flatMap((rs) => rs.slice(0, Math.ceil(CAP / bySource.size))).slice(0, CAP);

mkdirSync(THUMBS, { recursive: true });
const out = [];
const browser = await chromium.launch();
let done = 0, failed = 0;
const worker = async () => {
  let page = await browser.newPage({ viewport: { width: SIZE, height: SIZE } });
  page.setDefaultTimeout(parseInt(process.env.GALLERY_EXT_TIMEOUT || "45000", 10));
  let cdp = await page.context().newCDPSession(page);
  while (todo.length) {
    if (done > 0 && done % 25 === 0) {  // fresh page: WebGL contexts leak over many navigations
      await page.close().catch(() => {});
      page = await browser.newPage({ viewport: { width: SIZE, height: SIZE } });
      page.setDefaultTimeout(parseInt(process.env.GALLERY_EXT_TIMEOUT || "45000", 10));
      cdp = await page.context().newCDPSession(page);
    }
    const r = todo.shift();
    const hash = createHash("md5").update(r.row_id).digest("hex").slice(0, 10);
    const thumb = `ext-${hash}.png`;
    if (existsSync(`${THUMBS}/${thumb}`)) {
      out.push({ ...r, thumb });
    } else {
      try {
        await page.setContent(r.html, { waitUntil: "domcontentloaded", timeout: 20000 });
        await page.waitForSelector("canvas", { timeout: 8000 }).catch(() => {});
        await page.waitForTimeout(1200);
        // raw CDP capture: page.screenshot waits for the rAF loop to go quiet, these scenes never stop
        const shot = await cdp.send("Page.captureScreenshot", { format: "png" });
        writeFileSync(`${THUMBS}/${thumb}`, Buffer.from(shot.data, "base64"));
        out.push({ ...r, thumb });
      } catch (e) {
        failed++;
        if (failed <= 5) console.log("FAIL", r.row_id.slice(0, 50), e.message.split("\n")[0].slice(0, 120));
      }
    }
    done++;
    if (done % 100 === 0) console.log(`${done}/${todo.length + done} rendered, ${failed} failed`);
  }
  await page.close();
};
await Promise.all(Array.from({ length: PAR }, worker));
await browser.close();
writeFileSync(PICS, out.map((r) => JSON.stringify({
  row_id: r.row_id, text: r.text, source: r.source, license: r.license, thumb: r.thumb,
})).join("\n") + "\n");
console.log(`wrote ${out.length} pics (${failed} failed) -> ${PICS}`);
