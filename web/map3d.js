// Clip map: every clip as a thumbnail sprite at its 3D t-SNE (or PCA) position
// in CLIP-embedding space, so clips that look alike sit together.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { api, $, el, fmtTime, toast } from "./api.js";
import { state, on, addClipToTimeline } from "./state.js";
import { tagEditor } from "./tags.js";

const SCALE = 6;        // unit cube → world units
const SPRITE = 1.2;     // sprite long edge, world units

let renderer, scene, camera, controls, raycaster, group;
let method = "tsne";
let layout = null;      // fingerprint of the fit on screen
let sprites = [];       // THREE.Sprite, each with .userData.point
let hovered = null;
let selected = null;
let running = false;
let raf = null;
let statusTimer = null;
const textures = new Map();
const loader = new THREE.TextureLoader();

// "Nearest text": the selected clip's closest stock phrases (server/labels.py).
const LABELS_KEY = "splicebox.mapLabels";
let labelOpts = { on: false, n: 5 };
try { labelOpts = { ...labelOpts, ...JSON.parse(localStorage.getItem(LABELS_KEY) || "{}") }; } catch {}
let labelSeq = 0;

export function init() {
  const wrap = $("map-canvas-wrap");
  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setClearColor(0x0d0f12);
  wrap.prepend(renderer.domElement);

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(50, 1, 0.1, 200);
  camera.position.set(9, 6, 11);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.1;

  const box = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(SCALE * 2, SCALE * 2, SCALE * 2)),
    new THREE.LineBasicMaterial({ color: 0x2a2f37 }),
  );
  scene.add(box);
  group = new THREE.Group();
  scene.add(group);
  raycaster = new THREE.Raycaster();

  new ResizeObserver(resize).observe(wrap);

  const canvas = renderer.domElement;
  let down = null;
  canvas.addEventListener("pointerdown", (e) => (down = { x: e.clientX, y: e.clientY }));
  canvas.addEventListener("pointermove", (e) => setHover(pick(e), e));
  canvas.addEventListener("pointerleave", () => setHover(null));
  canvas.addEventListener("pointerup", (e) => {
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) return;
    const hit = pick(e);
    if (hit) select(hit);
  });
  canvas.addEventListener("dblclick", async (e) => {
    const hit = pick(e);
    if (!hit) return;
    const p = hit.userData.point;
    await addClipToTimeline(p.id);
    toast(`Added “${p.name}” to the timeline`);
  });

  for (const b of document.querySelectorAll("#map-method button")) {
    b.onclick = () => {
      method = b.dataset.method;
      for (const o of document.querySelectorAll("#map-method button")) o.classList.toggle("active", o === b);
      load();
    };
  }
  on("clips", () => { if (state.view === "map") load(); });

  const labelsBox = $("map-labels-on");
  const num = $("map-labels-n");
  labelsBox.checked = labelOpts.on;
  num.value = String(labelOpts.n);
  num.disabled = !labelOpts.on;
  const changed = () => {
    const n = Math.round(Number(num.value));
    labelOpts = { on: labelsBox.checked, n: Number.isFinite(n) ? Math.min(20, Math.max(1, n)) : 5 };
    num.disabled = !labelOpts.on;
    try { localStorage.setItem(LABELS_KEY, JSON.stringify(labelOpts)); } catch {}
    if (selected) renderLabels(selected.userData.point);
  };
  labelsBox.addEventListener("change", changed);
  num.addEventListener("change", changed);
}

export function show() {
  cancelAnimationFrame(raf);
  running = true;
  resize();
  load();
  const loop = () => {
    if (!running) return;
    controls.update();
    renderer.render(scene, camera);
    raf = requestAnimationFrame(loop);
  };
  loop();
}

export function hide() {
  running = false;
  cancelAnimationFrame(raf);
  clearTimeout(statusTimer);
  const v = $("map-selected").querySelector("video");
  v?.pause();
}

function resize() {
  const wrap = $("map-canvas-wrap");
  const w = wrap.clientWidth, h = wrap.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  renderer.domElement.style.width = "100%";
  renderer.domElement.style.height = "100%";
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

async function load() {
  clearTimeout(statusTimer);
  const data = await api.get(`/api/clips/map?method=${method}`);
  if (data.layout !== layout) {
    layout = data.layout;
    build(data.points);
  } else {
    const byId = new Map(data.points.map((p) => [p.id, p]));
    for (const s of sprites) {
      const p = byId.get(s.userData.point.id);
      if (p) s.userData.point = p;
    }
    if (selected) {
      const p = byId.get(selected.userData.point.id);
      if (p) {
        const nameEl = $("map-selected").querySelector(".name");
        if (nameEl) nameEl.textContent = p.name;
      }
    }
  }
  const status = $("map-status");
  if (!data.points.length && !data.pending) {
    status.textContent = "No clips yet. Cut some in the Clipper.";
  } else if (data.pending) {
    pollEmbedding(data.pending);
  } else {
    status.textContent = `${data.points.length} clip${data.points.length === 1 ? "" : "s"} · ${method === "tsne" ? "t-SNE" : "PCA"} of CLIP embeddings`;
  }
}

async function pollEmbedding(pending) {
  const s = await api.get("/api/embed/status");
  const status = $("map-status");
  if (s.state === "error") {
    status.textContent = `Embedding failed: ${s.error}`;
    return;
  }
  if (s.phase === "download") {
    const mb = (b) => (b / 1e6).toFixed(0);
    status.textContent = `Downloading CLIP model… ${mb(s.done)}${s.total ? ` / ${mb(s.total)}` : ""} MB`;
  } else if (s.phase === "embed") {
    status.textContent = `Embedding clips… ${s.done} / ${s.total}`;
  } else {
    status.textContent = `Embedding ${pending} clip${pending === 1 ? "" : "s"}…`;
  }
  if (s.state === "done") {
    load();
  } else if (running) {
    statusTimer = setTimeout(() => pollEmbedding(pending), 700);
  }
}

function texture(url) {
  if (!textures.has(url)) {
    const tex = loader.load(url, (t) => {
      // Size each sprite to its own thumbnail's aspect once it's known.
      for (const s of sprites) if (s.material.map === t) fitSprite(s);
    });
    tex.colorSpace = THREE.SRGBColorSpace;
    textures.set(url, tex);
  }
  return textures.get(url);
}

function fitSprite(s, k = 1) {
  const img = s.material.map?.image;
  const aspect = img && img.width ? img.width / img.height : 16 / 9;
  const w = aspect >= 1 ? SPRITE : SPRITE * aspect;
  const h = aspect >= 1 ? SPRITE / aspect : SPRITE;
  s.scale.set(w * k, h * k, 1);
}

function build(points) {
  for (const s of sprites) { group.remove(s); s.material.dispose(); }
  sprites = points.map((p) => {
    const mat = new THREE.SpriteMaterial({ map: texture(p.thumb_url) });
    const s = new THREE.Sprite(mat);
    s.position.set(p.x * SCALE, p.y * SCALE, p.z * SCALE);
    s.userData.point = p;
    fitSprite(s);
    group.add(s);
    return s;
  });
  hovered = null;
  if (selected) {
    const again = sprites.find((s) => s.userData.point.id === selected.userData.point.id);
    selected = null;
    if (again) select(again, false);
    else clearSelected();
  }
}

function clearSelected() {
  const panel = $("map-selected");
  panel.querySelector("video")?.pause();
  panel.classList.add("empty");
  panel.textContent = "No clip selected.";
}

function pick(e) {
  const r = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const hits = raycaster.intersectObjects(sprites, false);
  return hits[0]?.object ?? null;
}

function emphasize(s) {
  if (!s) return;
  fitSprite(s, s === selected ? 1.6 : s === hovered ? 1.3 : 1);
  s.renderOrder = s === selected || s === hovered ? 1 : 0;
}

function setHover(s, e) {
  const tip = $("map-tooltip");
  if (hovered !== s) {
    const prev = hovered;
    hovered = s;
    emphasize(prev);
    emphasize(s);
  }
  renderer.domElement.style.cursor = s ? "pointer" : "";
  if (!s || !e) { tip.hidden = true; return; }
  const p = s.userData.point;
  const r = renderer.domElement.getBoundingClientRect();
  tip.textContent = `${p.name} · ${p.duration.toFixed(1)} s`;
  tip.style.left = `${e.clientX - r.left + 14}px`;
  tip.style.top = `${e.clientY - r.top + 10}px`;
  tip.hidden = false;
}

function select(s, retarget = true) {
  const prev = selected;
  selected = s;
  emphasize(prev);
  emphasize(s);
  if (retarget) controls.target.copy(s.position);
  showSelected(s.userData.point);
}

function showSelected(p) {
  const panel = $("map-selected");
  panel.classList.remove("empty");
  let media;
  if (p.kind === "image") {
    media = el("img", { src: `/api/sources/${p.source_id}/media`, style: { width: "100%", borderRadius: "6px" } });
  } else {
    // Loop just the clip's range.
    media = el("video", { src: `/api/sources/${p.source_id}/media#t=${p.in_t},${p.out_t}`, muted: true, autoplay: true, playsinline: true });
    media.muted = true;
    media.addEventListener("timeupdate", () => {
      if (media.currentTime >= p.out_t - 0.03 || media.currentTime < p.in_t - 0.5) {
        media.currentTime = p.in_t;
        media.play().catch(() => {});
      }
    });
  }
  panel.replaceChildren(
    media,
    el("div", { class: "name" }, p.name),
    el("div", { class: "hint mono" }, p.kind === "image" ? `still · ${p.duration.toFixed(1)} s`
      : `${fmtTime(p.in_t)} → ${fmtTime(p.out_t)} · ${p.duration.toFixed(2)} s`),
    el("div", { class: "row", style: { marginTop: "8px" } },
      el("button", {
        class: "primary",
        onclick: async () => {
          await addClipToTimeline(p.id);
          toast(`Added “${p.name}” to the timeline`);
        },
      }, "Add to timeline"),
      el("button", {
        onclick: () => {
          state.sourceId = p.source_id;
          document.querySelector('#tabs button[data-view="clipper"]').click();
        },
      }, "Open source")),
    tagEditor({
      tags: p.tags ?? [],
      onSave: async (tags) => {
        const out = await api.put(`/api/clips/${p.id}/tags`, { tags });
        p.tags = out.tags;
        return out.tags;
      },
    }),
    el("div", { class: "labels-slot" }),
  );
  renderLabels(p);
}

// `quiet` re-checks a pending clip without flashing the loading line.
async function renderLabels(p, quiet = false) {
  const slot = $("map-selected").querySelector(".labels-slot");
  if (!slot) return;
  const seq = ++labelSeq;
  if (!labelOpts.on) { slot.replaceChildren(); return; }
  if (!quiet) slot.replaceChildren(el("div", { class: "hint" }, "Finding nearest text…"));
  let data;
  try {
    data = await api.get(`/api/clips/${p.id}/labels?n=${labelOpts.n}`);
  } catch (err) {
    if (seq === labelSeq) slot.replaceChildren(el("div", { class: "hint" }, `Nearest text failed: ${err.message}`));
    return;
  }
  // The selection (or the options) changed while this was in flight.
  if (seq !== labelSeq) return;
  if (!data.available) {
    slot.replaceChildren(el("div", { class: "hint" }, "No text vocabulary available."));
    return;
  }
  if (data.pending) {
    slot.replaceChildren(el("div", { class: "hint" }, "This clip isn't embedded yet. Waiting for it…"));
    // The server has started the embed job; check again until it lands, unless
    // the selection, the options or the view changed in the meantime.
    setTimeout(() => {
      if (seq === labelSeq && state.view === "map" && slot.isConnected) renderLabels(p, true);
    }, 2000);
    return;
  }
  // Image-text cosines crowd into a band ~0.05 wide, so bars measured from 0
  // would all look full; measure them over that band below the top score.
  const top = data.labels[0]?.score ?? 0;
  const base = top - 0.05;
  const barPct = (s) => Math.max(4, Math.min(100, ((s - base) / (top - base)) * 100));
  slot.replaceChildren(
    el("h3", { style: { marginTop: "12px" } }, "Nearest text"),
    el("ol", { class: "labels" }, ...data.labels.map((l) => el("li", {},
      el("span", {}, l.text),
      el("span", { class: "score mono" }, l.score.toFixed(2)),
      el("div", { class: "bar" }, el("div", { style: { width: `${barPct(l.score)}%` } }))))),
    el("div", { class: "hint", style: { marginTop: "6px" } },
      "The closest of ~850 stock phrases by CLIP cosine. There is always a closest one, so compare the scores rather than trusting the top match."),
  );
}
