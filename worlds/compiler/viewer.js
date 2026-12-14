// world.v1 viewer: draws a scene built by worlds/compiler/build.py (embedded as JSON) with three.js.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const scene = JSON.parse(document.getElementById("scene").textContent);
const NAMED = {
  red: "#c0392b", orange: "#e67e22", yellow: "#f1c40f", green: "#4f8a3a", blue: "#2e6fb5", purple: "#7d4fa0",
  pink: "#e88aa8", brown: "#7a5232", black: "#222222", white: "#f4f4f4", grey: "#8a8a8a", beige: "#d9c7a7",
  teal: "#2e8a86", navy: "#22365e", gold: "#d4af37", silver: "#c0c4c8",
};
const MATERIALS = {
  wood: { roughness: 0.85 }, stone: { roughness: 0.95 }, metal: { roughness: 0.35, metalness: 0.75 },
  glass: { roughness: 0.05, transparent: true, opacity: 0.45 }, grass: { roughness: 1 }, sand: { roughness: 1 },
  water: { roughness: 0.15, transparent: true, opacity: 0.8 }, snow: { roughness: 0.9 }, brick: { roughness: 0.9 },
  plastic: { roughness: 0.4 }, fabric: { roughness: 1 },
};
const MATERIAL_COLORS = {
  wood: "#9a6b3f", stone: "#8d8c86", metal: "#9aa0a6", glass: "#bfe3f5", grass: "#5f9e45", sand: "#e2c98f",
  water: "#3d7fb5", snow: "#f4f7fb", brick: "#a2513b", plastic: "#d0d0d0", fabric: "#b9a58f",
};
const SKIES = {
  dawn: { bg: "#f2c6a8", sun: "#ffd2a6", sunI: 2.2, sunPos: [1, 0.25, 0.4], hemi: ["#ffe6d0", "#5b4a44", 1.0] },
  day: { bg: "#a9d4f5", sun: "#ffffff", sunI: 3.0, sunPos: [0.6, 1, 0.4], hemi: ["#dff1ff", "#4a5a3a", 1.2] },
  sunset: { bg: "#f39b6d", sun: "#ffb27a", sunI: 2.4, sunPos: [-1, 0.22, 0.3], hemi: ["#ffd0b0", "#4a3a4a", 0.9] },
  night: { bg: "#0e1630", sun: "#a9bcff", sunI: 1.5, sunPos: [0.3, 1, -0.4], hemi: ["#5a6fa8", "#1c1a2e", 1.15] },
  overcast: { bg: "#b9bfc6", sun: "#f0f0f0", sunI: 1.2, sunPos: [0.2, 1, 0.3], hemi: ["#dde2e8", "#55595e", 1.4] },
  indoor: { bg: "#2a2622", sun: "#fff1dc", sunI: 1.4, sunPos: [0.4, 1, 0.6], hemi: ["#fff4e6", "#3a3028", 1.0] },
};

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
document.body.appendChild(renderer.domElement);

const world = new THREE.Scene();
const size = scene.terrain.size;
const sky = SKIES[scene.sky.preset];
// Diorama look: the world sits on a tile over a dark backdrop; the plan's sky sets the light, not the background.
world.background = new THREE.Color("#1b1e2e");
world.add(new THREE.HemisphereLight(sky.hemi[0], sky.hemi[1], sky.hemi[2]));
const sun = new THREE.DirectionalLight(sky.sun, sky.sunI);
sun.position.set(...sky.sunPos.map((v) => v * size));
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -size * 0.7, right: size * 0.7, top: size * 0.7, bottom: -size * 0.7, far: size * 4 });
sun.shadow.bias = -0.0005;
world.add(sun);

const geometries = new Map();
function geometry(part) {
  const key = part.shape + (part.taper ?? "") + (part.shape === "blob" ? part.seed : "");
  if (geometries.has(key)) return geometries.get(key);
  let g;
  if (part.shape === "box") g = new THREE.BoxGeometry(1, 1, 1);
  else if (part.shape === "cylinder") g = new THREE.CylinderGeometry(0.5 * (part.taper ?? 1), 0.5, 1, 16);
  else if (part.shape === "cone") g = new THREE.ConeGeometry(0.5, 1, 16);
  else if (part.shape === "sphere") g = new THREE.SphereGeometry(0.5, 20, 14);
  else if (part.shape === "blob") {
    g = new THREE.IcosahedronGeometry(0.5, 2);
    const p = g.attributes.position, v = new THREE.Vector3();
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      const n = Math.sin(v.x * 12.9 + part.seed) * Math.cos(v.y * 7.3 + part.seed * 1.7) * Math.sin(v.z * 9.1);
      v.multiplyScalar(1 + 0.18 * n);
      p.setXYZ(i, v.x, v.y, v.z);
    }
  } else {
    const s = new THREE.Shape([new THREE.Vector2(-0.5, -0.5), new THREE.Vector2(0.5, -0.5), new THREE.Vector2(0, 0.5)]);
    g = new THREE.ExtrudeGeometry(s, { depth: 1, bevelEnabled: false }).translate(0, 0, -0.5).rotateY(Math.PI / 2);
  }
  g.computeVertexNormals();
  geometries.set(key, g);
  return g;
}

const materials = new Map();
function material(part) {
  const color = NAMED[part.color] ?? part.color ?? MATERIAL_COLORS[part.material] ?? "#bbbbbb";
  const key = color + (part.material ?? "");
  if (materials.has(key)) return materials.get(key);
  const glow = color === "#ff8c2a" || color === "#fff3c4";
  const m = new THREE.MeshStandardMaterial({
    color, flatShading: true, ...(MATERIALS[part.material] ?? { roughness: 0.8 }),
    ...(glow ? { emissive: color, emissiveIntensity: 1.2 } : {}),
  });
  materials.set(key, m);
  return m;
}

function partMatrix(part) {
  const r = (part.rot ?? [0, 0, 0]).map(THREE.MathUtils.degToRad);
  return new THREE.Matrix4().compose(
    new THREE.Vector3(...part.at), new THREE.Quaternion().setFromEuler(new THREE.Euler(r[0], r[1], r[2])),
    new THREE.Vector3(...part.size),
  );
}

// Fires, lamps and lanterns glow; at dusk and night they also light their surroundings (a few lights at most).
const GLOWS = new Set(["#ff8c2a", "#fff3c4"]);
const darkSky = ["night", "sunset", "dawn", "indoor"].includes(scene.sky.preset);
let lights = 0;
for (const obj of scene.objects) {
  const group = new THREE.Group();
  group.position.set(...obj.pos);
  group.rotation.y = THREE.MathUtils.degToRad(obj.rot);
  for (const part of obj.parts) {
    const mesh = new THREE.Mesh(geometry(part), material(part));
    mesh.applyMatrix4(partMatrix(part));
    mesh.castShadow = mesh.receiveShadow = true;
    group.add(mesh);
    if (darkSky && GLOWS.has(part.color) && lights < 12) {
      const glow = new THREE.PointLight(part.color === "#ff8c2a" ? "#ffad5c" : "#ffe7b0", scene.sky.preset === "night" ? 30 : 12, size * 0.35, 1.6);
      glow.position.set(part.at[0], part.at[1] + part.size[1] * 0.6, part.at[2]);
      group.add(glow);
      lights++;
    }
  }
  world.add(group);
}

const copyMatrix = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0);
for (const entry of scene.scatter) {
  for (const part of entry.parts) {
    const mesh = new THREE.InstancedMesh(geometry(part), material(part), entry.copies.length);
    const local = partMatrix(part);
    entry.copies.forEach(([x, y, z, rot, s], i) => {
      q.setFromAxisAngle(up, THREE.MathUtils.degToRad(rot));
      copyMatrix.compose(new THREE.Vector3(x, y, z), q, new THREE.Vector3(s, s, s)).multiply(local);
      mesh.setMatrixAt(i, copyMatrix);
    });
    mesh.castShadow = mesh.receiveShadow = true;
    world.add(mesh);
  }
}

const t = scene.terrain;
if (t.preset === "room") {
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(size, size).rotateX(-Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: "#a8784c", roughness: 0.8 }));
  floor.receiveShadow = true;
  world.add(floor);
  const wallMat = new THREE.MeshStandardMaterial({ color: "#efe6d8", roughness: 0.95 });
  for (const [x, z, ry] of [[0, -size / 2, 0], [0, size / 2, Math.PI], [-size / 2, 0, Math.PI / 2], [size / 2, 0, -Math.PI / 2]]) {
    const wall = new THREE.Mesh(new THREE.PlaneGeometry(size, t.wall_height), wallMat);
    wall.position.set(x, t.wall_height / 2, z);
    wall.rotation.y = ry;
    wall.receiveShadow = true;
    world.add(wall);
  }
  const slab = new THREE.Mesh(new THREE.BoxGeometry(size + 0.2, 0.35, size + 0.2),
    new THREE.MeshStandardMaterial({ color: "#5a3d2a", roughness: 0.9, flatShading: true }));
  slab.position.y = -0.176;
  slab.receiveShadow = true;
  world.add(slab);
  const lamp = new THREE.PointLight("#ffd9a8", 12, size * 3);
  lamp.position.set(0, t.wall_height - 0.3, 0);
  lamp.castShadow = true;
  world.add(lamp);
} else {
  const n = t.grid, g = new THREE.PlaneGeometry(size, size, n - 1, n - 1).rotateX(-Math.PI / 2);
  const pos = g.attributes.position;
  let top = 0;
  for (let k = 0; k < pos.count; k++) { pos.setY(k, t.heights[k]); top = Math.max(top, t.heights[k]); }
  const geo = g.toNonIndexed();
  geo.computeVertexNormals();
  const colors = [], p = geo.attributes.position, nrm = geo.attributes.normal, c = new THREE.Color();
  const water = scene.water.length ? Math.min(...scene.water.map((w) => w.level)) : -Infinity;
  const sandy = ["dunes", "beach"].includes(t.preset) || scene.desert;
  for (let k = 0; k < p.count; k += 3) {
    const y = (p.getY(k) + p.getY(k + 1) + p.getY(k + 2)) / 3, steep = 1 - nrm.getY(k);
    if (t.snow > 0 && y > top * (1 - t.snow)) c.set("#f2f5f9");
    else if (steep > 0.35) c.set("#7f7a70");
    else if (sandy || y < water + 0.8) c.set("#dcc38c");
    else c.set(y > top * 0.6 ? "#6f8f4a" : "#6a9a4b");
    c.offsetHSL(0, 0, ((k * 7919) % 13) / 260);
    for (let v = 0; v < 3; v++) colors.push(c.r, c.g, c.b);
  }
  geo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  const ground = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, flatShading: true, roughness: 1 }));
  ground.receiveShadow = true;
  world.add(ground);
  const waterMat = new THREE.MeshStandardMaterial({ color: "#3a7fb8", roughness: 0.12, metalness: 0.1, transparent: true, opacity: 0.82, side: THREE.DoubleSide });
  for (const w of scene.water) {
    const sheet = new THREE.Mesh(w.r ? new THREE.CircleGeometry(w.r, 64) : new THREE.PlaneGeometry(size, size), waterMat);
    sheet.rotation.x = -Math.PI / 2;
    sheet.position.set(w.x, w.level, w.z);
    world.add(sheet);
  }
  buildBase(t, scene.water.find((w) => !w.r), waterMat);
}

// The tile's earth: cliff sides from the terrain edge down to a flat bottom, and a clear water face where the sea meets the edge.
function buildBase(t, sea, waterMat) {
  const n = t.grid, step = size / (n - 1), h = t.heights;
  const low = Math.min(...h), bottom = low - Math.max(size * 0.12, 2);
  const edges = [[], [], [], []];
  for (let i = 0; i < n; i++) {
    edges[0].push([-size / 2 + i * step, -size / 2, h[i]]);
    edges[1].push([-size / 2 + i * step, size / 2, h[(n - 1) * n + i]]);
    edges[2].push([-size / 2, -size / 2 + i * step, h[i * n]]);
    edges[3].push([size / 2, -size / 2 + i * step, h[i * n + n - 1]]);
  }
  // Unlit earth with fixed per-side shade, so the slab reads in any sky (the +z face lit, the +x face in shade).
  const soil = [], soilColors = [], water = [], top = new THREE.Color("#94683f"), deep = new THREE.Color("#4a2f1c");
  const shade = [0.55, 1.0, 0.55, 0.78];
  const quad = (out, a, b, ya, yb, za, zb) => out.push(a[0], ya, a[1], b[0], yb, b[1], b[0], zb, b[1], a[0], ya, a[1], b[0], zb, b[1], a[0], za, a[1]);
  edges.forEach((edge, side) => {
    for (let i = 0; i < edge.length - 1; i++) {
      const a = [edge[i][0], edge[i][1]], b = [edge[i + 1][0], edge[i + 1][1]];
      quad(soil, a, b, edge[i][2], edge[i + 1][2], bottom, bottom);
      for (const y of [edge[i][2], edge[i + 1][2], bottom, edge[i][2], bottom, bottom]) {
        const c = deep.clone().lerp(top, (y - bottom) / Math.max(1e-6, edge[i][2] - bottom)).multiplyScalar(shade[side]);
        soilColors.push(c.r, c.g, c.b);
      }
      if (sea && (edge[i][2] < sea.level || edge[i + 1][2] < sea.level)) {
        quad(water, a, b, sea.level, sea.level, Math.min(edge[i][2], sea.level), Math.min(edge[i + 1][2], sea.level));
      }
    }
  });
  const sides = new THREE.BufferGeometry();
  sides.setAttribute("position", new THREE.Float32BufferAttribute(soil, 3));
  sides.setAttribute("color", new THREE.Float32BufferAttribute(soilColors, 3));
  sides.computeVertexNormals();
  world.add(new THREE.Mesh(sides, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide })));
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(size, size).rotateX(Math.PI / 2), new THREE.MeshStandardMaterial({ color: "#2e1f15" }));
  floor.position.y = bottom;
  world.add(floor);
  if (water.length) {
    const face = new THREE.BufferGeometry();
    face.setAttribute("position", new THREE.Float32BufferAttribute(water, 3));
    face.computeVertexNormals();
    world.add(new THREE.Mesh(face, waterMat));
  }
}

// Orthographic corner view, like a model on a table; zoom, orbit and pan are clamped so the tile never vanishes.
const peak = t.preset === "room" ? t.wall_height : Math.max(...t.heights);
const centre = new THREE.Vector3(0, t.preset === "room" ? t.wall_height * 0.3 : peak * 0.5 - size * 0.04, 0);
const frame = () => {
  const aspect = window.innerWidth / window.innerHeight;
  const half = Math.max(size * 0.66 + peak * 0.45, (size * 0.82) / aspect);
  return [-half * aspect, half * aspect, half, -half];
};
const camera = new THREE.OrthographicCamera(...frame(), 0.1, size * 20);
camera.position.copy(centre).addScaledVector(new THREE.Vector3(1, 0.82, 1).normalize(), size * 3);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(centre);
controls.enableDamping = true;
Object.assign(controls, { minZoom: 0.6, maxZoom: 8, minPolarAngle: 0.15, maxPolarAngle: Math.PI * 0.42, zoomToCursor: false });
controls.addEventListener("change", () => {
  const lim = size * 0.5, tg = controls.target;
  tg.set(THREE.MathUtils.clamp(tg.x, -lim, lim), THREE.MathUtils.clamp(tg.y, -size * 0.1, peak + 1), THREE.MathUtils.clamp(tg.z, -lim, lim));
});
controls.update();
document.getElementById("info").textContent = `${scene.title}: ${scene.objects.length} objects, ${scene.scatter.reduce((a, s) => a + s.copies.length, 0)} scattered`;

window.addEventListener("resize", () => {
  [camera.left, camera.right, camera.top, camera.bottom] = frame();
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
renderer.setAnimationLoop(() => { controls.update(); renderer.render(world, camera); });
