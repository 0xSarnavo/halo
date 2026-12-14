// item.v1 viewer: draws the items built by worlds/items/page.py (embedded as JSON), one card each, with three.js.
// One renderer on a transparent canvas laid over the page draws every visible card through a scissor rectangle,
// so a page can hold more items than the browser's WebGL context limit.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const entries = JSON.parse(document.getElementById("items").textContent);
const canvas = document.getElementById("stage");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.setScissorTest(true);
renderer.shadowMap.enabled = true;

const KINDS = {
  "": { roughness: 0.75 },
  metal: { roughness: 0.32, metalness: 0.7 },
  glow: { roughness: 0.6, emissiveIntensity: 1.1 },
};

function materialFor(kind, colors) {
  const m = new THREE.MeshStandardMaterial({ flatShading: true, vertexColors: colors, ...KINDS[kind] });
  if (kind === "glow") m.emissive = new THREE.Color("#ffd98a");
  return m;
}

// Low-poly skin: one non-indexed geometry per material kind, every triangle coloured by its block.
function buildMesh(mesh) {
  const group = new THREE.Group(), color = new THREE.Color();
  const byKind = {};
  for (let t = 0; t < mesh.b.length; t++) {
    const [, hex, kind] = mesh.palette[mesh.b[t]];
    const bucket = (byKind[kind] ??= { pos: [], col: [] });
    color.set(hex);
    for (let k = 0; k < 3; k++) {
      const i = mesh.t[3 * t + k] * 3;
      bucket.pos.push(mesh.v[i], mesh.v[i + 1], mesh.v[i + 2]);
      bucket.col.push(color.r, color.g, color.b);
    }
  }
  for (const [kind, { pos, col }] of Object.entries(byKind)) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    geo.computeVertexNormals();
    const m = new THREE.Mesh(geo, materialFor(kind, true));
    m.castShadow = m.receiveShadow = true;
    group.add(m);
  }
  return group;
}

// Blocks: one instanced unit cube per material kind; `cells` is flat [x, y, z, palette index, ...].
function buildBlocks(blocks) {
  const group = new THREE.Group(), cube = new THREE.BoxGeometry(1, 1, 1);
  const m4 = new THREE.Matrix4(), color = new THREE.Color();
  const byKind = {};
  for (let i = 0; i < blocks.cells.length; i += 4) (byKind[blocks.palette[blocks.cells[i + 3]][2]] ??= []).push(i);
  for (const [kind, starts] of Object.entries(byKind)) {
    const inst = new THREE.InstancedMesh(cube, materialFor(kind, false), starts.length);
    starts.forEach((i, k) => {
      const c = blocks.cells;
      m4.makeTranslation(c[i] + 0.5, c[i + 1] + 0.5, c[i + 2] + 0.5);
      inst.setMatrixAt(k, m4);
      inst.setColorAt(k, color.set(blocks.palette[c[i + 3]][1]));
    });
    inst.castShadow = inst.receiveShadow = true;
    group.add(inst);
  }
  return group;
}

function bounds(mesh) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < mesh.v.length; i += 3) {
    for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], mesh.v[i + a]); hi[a] = Math.max(hi[a], mesh.v[i + a]); }
  }
  return mesh.v.length ? { lo, hi } : { lo: [0, 0, 0], hi: [1, 1, 1] };
}

// Diorama look: the item stands on a dark slab under a warm key light, over a dark backdrop.
function buildCard(entry, index) {
  const el = document.createElement("div");
  el.className = "card";
  el.innerHTML = `<div class="view"></div><div class="cap"><b></b><span class="muted"></span></div>
    <details><summary class="muted">Answer</summary><pre></pre></details>`;
  el.querySelector("b").textContent = entry.title;
  el.querySelector(".muted").textContent = entry.caption ?? "";
  if (entry.text) el.querySelector("pre").textContent = entry.text;
  else el.querySelector("details").remove();
  document.getElementById("grid").appendChild(el);

  const { lo, hi } = bounds(entry.mesh);
  const centre = new THREE.Vector3((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
  const radius = Math.max(1, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2);
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight("#e8eeff", "#2a2438", 1.2));
  const sun = new THREE.DirectionalLight("#fff1dc", 2.4);
  sun.position.set(centre.x + radius * 1.4, centre.y + radius * 3, centre.z + radius * 2);
  sun.target.position.copy(centre);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  Object.assign(sun.shadow.camera, { left: -radius * 1.5, right: radius * 1.5, top: radius * 1.5, bottom: -radius * 1.5, far: radius * 8 });
  scene.add(sun, sun.target);
  const slab = new THREE.Mesh(
    new THREE.CylinderGeometry(radius * 1.15, radius * 1.2, radius * 0.12, 48),
    new THREE.MeshStandardMaterial({ color: "#3a3550", roughness: 0.9 }),
  );
  slab.position.set(centre.x, lo[1] - radius * 0.06, centre.z);
  slab.receiveShadow = true;
  scene.add(slab);

  const camera = new THREE.PerspectiveCamera(30, 1, radius * 0.05, radius * 30);
  camera.position.copy(centre).add(new THREE.Vector3(1, 0.62, 1).normalize().multiplyScalar(radius * 4.8));
  const controls = new OrbitControls(camera, el.querySelector(".view"));
  controls.target.copy(centre);
  controls.enableDamping = true;
  controls.enablePan = false;
  Object.assign(controls, { minDistance: radius * 1.6, maxDistance: radius * 8, maxPolarAngle: Math.PI * 0.62 });
  controls.update();

  const card = { el, scene, camera, controls, model: null, entry, index };
  card.show = (blocks) => {
    if (card.model) scene.remove(card.model);
    card.model = blocks && entry.blocks ? buildBlocks(entry.blocks) : buildMesh(entry.mesh);
    scene.add(card.model);
  };
  card.show(false);
  return card;
}

const cards = entries.map(buildCard);
const toggles = { mesh: document.getElementById("asMesh"), blocks: document.getElementById("asBlocks") };
if (!entries.some((e) => e.blocks)) toggles.blocks.disabled = true;
toggles.mesh.onclick = () => { cards.forEach((c) => c.show(false)); toggles.mesh.classList.add("on"); toggles.blocks.classList.remove("on"); };
toggles.blocks.onclick = () => { cards.forEach((c) => c.show(true)); toggles.blocks.classList.add("on"); toggles.mesh.classList.remove("on"); };

renderer.setAnimationLoop(() => {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.floor(w * renderer.getPixelRatio()) || canvas.height !== Math.floor(h * renderer.getPixelRatio())) {
    renderer.setSize(w, h, false);
  }
  renderer.setScissor(0, 0, w, h);
  renderer.setClearColor("#000000", 0);
  renderer.clear();
  for (const card of cards) {
    const r = card.el.querySelector(".view").getBoundingClientRect();
    if (r.bottom < 0 || r.top > h || r.right < 0 || r.left > w) continue;
    card.controls.update();
    card.camera.aspect = r.width / r.height;
    card.camera.updateProjectionMatrix();
    const bottom = h - r.bottom;
    renderer.setViewport(r.left, bottom, r.width, r.height);
    renderer.setScissor(r.left, bottom, r.width, r.height);
    renderer.setClearColor("#232738", 1);
    renderer.clear();
    renderer.render(card.scene, card.camera);
  }
});
