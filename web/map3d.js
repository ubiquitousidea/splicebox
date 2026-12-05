// Filter clips: every clip as a thumbnail sprite at its 3D t-SNE (or PCA)
// position in CLIP-embedding space, so clips that look alike sit together.
//
// Review: → steps to the nearest unreviewed clip (marking the one it leaves as
// kept), ← walks back through the reviewed clips in the order they were first
// reviewed, `x` rejects / un-rejects and 1–9 reject with a named reason.
// `s` splits the selected clip at the playhead, so half of it can be rejected.
//
// Filter: length in frames, source file size, tag and review state. Clips that
// fail it are hidden, and → / ← skip them.
//
// Preview: space plays / pauses the selected clip, `,` / `.` step one frame
// and ⇧, / ⇧. one second. Playback loops the clip's in→out range.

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

// Review state lives on each point (review, reject_reason, reviewed_at).
let reasons = [];       // rejection reasons; index i is number key i + 1
let embedPending = 0;   // the status line belongs to the embed poll while > 0
let busy = false;       // a review request is in flight; drop keys until it lands

// Filter: clips that fail it are hidden, and → skips them. Empty bounds are off.
// A clip with no frame rate (a still) or no known source size passes that test.
const FILTER_KEY = "splicebox.mapFilter";
const NO_FILTER = {
  minFrames: "", maxFrames: "", minMB: "", maxMB: "", tag: "",
  unreviewed: true, kept: true, rejected: true,
};
let filter = { ...NO_FILTER };
try {
  filter = { ...filter, ...JSON.parse(localStorage.getItem(FILTER_KEY) || "{}") };
  // Before the filter existed, hiding rejected clips was its own setting.
  if (localStorage.getItem("splicebox.mapShowRejected") === "0" && !localStorage.getItem(FILTER_KEY)) {
    filter.rejected = false;
  }
} catch {}
const FILTER_INPUTS = { minFrames: "map-f-min-frames", maxFrames: "map-f-max-frames", minMB: "map-f-min-mb", maxMB: "map-f-max-mb" };
const FILTER_BOXES = { unreviewed: "map-f-unreviewed", kept: "map-f-kept", rejected: "map-f-rejected" };

// Side panel width as a fraction of the view, set by dragging #map-divider.
const SPLIT_KEY = "splicebox.mapSplit";

// The selected clip's preview: { video, p, head, time }, or null for an image
// or no selection.
let cur = null;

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
  initDivider();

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
  labelsBox.addEventListener("change", () => { labelsBox.blur(); changed(); });
  num.addEventListener("change", changed);

  initFilter();
  on("tags", () => { renderTagOptions(); applyFilter(); });
  $("map-review-reset").onclick = async () => {
    const out = await api.post("/api/clips/review/reset");
    for (const s of sprites) {
      const p = s.userData.point;
      if (p.review === "kept") { p.review = null; p.reviewed_at = null; }
    }
    renderProgress();
    if (selected) renderReviewState(selected.userData.point);
    toast(`${out.cleared} kept clip${out.cleared === 1 ? "" : "s"} marked unreviewed`);
  };
  api.get("/api/reject-reasons").then((r) => { reasons = r; renderReasons(); });
}

export function onKey(e) {
  // e.code, because Shift turns `,` / `.` into `<` / `>` in e.key.
  if (e.key === " " || e.code === "Comma" || e.code === "Period") {
    e.preventDefault();
    if (!cur) return;
    if (e.key === " ") togglePlay();
    else {
      const d = e.shiftKey ? 1 : frameLen();
      step(e.code === "Comma" ? -d : d);
    }
  } else if (e.key === "ArrowRight") {
    e.preventDefault();
    run(goForward);
  } else if (e.key === "ArrowLeft") {
    e.preventDefault();
    run(goBack);
  } else if (e.key === "x" || e.key === "X") {
    e.preventDefault();
    run(toggleReject);
  } else if (e.key === "s" || e.key === "S") {
    e.preventDefault();
    run(splitSelected);
  } else if (/^[1-9]$/.test(e.key) && Number(e.key) <= reasons.length) {
    e.preventDefault();
    run(() => rejectWith(Number(e.key) - 1));
  }
}

// A focused input, select or checkbox counts as typing (isTyping), which would
// swallow the review keys, so each control lets go of focus once it's used.
function initFilter() {
  for (const [k, id] of Object.entries(FILTER_INPUTS)) {
    const input = $(id);
    input.value = filter[k];
    input.addEventListener("input", () => { filter[k] = input.value.trim(); applyFilter(); });
    input.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === "Escape") input.blur(); });
  }
  for (const [k, id] of Object.entries(FILTER_BOXES)) {
    const box = $(id);
    box.checked = filter[k];
    box.addEventListener("change", () => { box.blur(); filter[k] = box.checked; applyFilter(); });
  }
  const tag = $("map-f-tag");
  tag.addEventListener("change", () => { tag.blur(); filter.tag = tag.value; applyFilter(); });
  $("map-filter-clear").onclick = () => {
    filter = { ...NO_FILTER };
    for (const [k, id] of Object.entries(FILTER_INPUTS)) $(id).value = "";
    for (const id of Object.values(FILTER_BOXES)) $(id).checked = true;
    tag.value = "";
    applyFilter();
  };
  renderTagOptions();
}

function bound(v) {
  const n = v === "" ? NaN : Number(v);
  return Number.isFinite(n) ? n : null;
}

function isFiltering() {
  return Object.keys(FILTER_INPUTS).some((k) => bound(filter[k]) != null)
    || Object.keys(FILTER_BOXES).some((k) => !filter[k]) || !!filter.tag;
}

const clipFrames = (p) => (p.fps > 0 ? Math.round(p.duration * p.fps) : null);

function passes(p) {
  if (!filter[p.review ?? "unreviewed"]) return false;
  if (filter.tag && !(p.tags ?? []).includes(filter.tag)) return false;
  const frames = clipFrames(p);
  if (frames != null) {
    const lo = bound(filter.minFrames), hi = bound(filter.maxFrames);
    if ((lo != null && frames < lo) || (hi != null && frames > hi)) return false;
  }
  if (p.source_size != null) {
    const mb = p.source_size / 1e6;
    const lo = bound(filter.minMB), hi = bound(filter.maxMB);
    if ((lo != null && mb < lo) || (hi != null && mb > hi)) return false;
  }
  return true;
}

function applyFilter() {
  try { localStorage.setItem(FILTER_KEY, JSON.stringify(filter)); } catch {}
  $("map-filter-clear").disabled = !isFiltering();
  for (const s of sprites) applyReviewLook(s);
  renderCount();
}

// Tags on the clips in the map, plus the chosen one so it never vanishes from the list.
function renderTagOptions() {
  const names = new Set(sprites.flatMap((s) => s.userData.point.tags ?? []));
  if (filter.tag) names.add(filter.tag);
  $("map-f-tag").replaceChildren(
    el("option", { value: "" }, "All"),
    ...[...names].sort().map((t) => el("option", { value: t, selected: t === filter.tag }, t)),
  );
}

// The canvas follows through the ResizeObserver on its wrap. CSS min/max-width
// keep both sides usable whatever fraction is stored.
function initDivider() {
  const view = $("view-map");
  const side = view.querySelector(".map-side");
  const bar = $("map-divider");
  let frac = 0.5;
  try {
    const saved = Number(localStorage.getItem(SPLIT_KEY));
    if (saved > 0 && saved < 1) frac = saved;
  } catch {}
  const apply = () => { side.style.width = `${(frac * 100).toFixed(2)}%`; };
  const save = () => { try { localStorage.setItem(SPLIT_KEY, String(frac)); } catch {} };
  apply();

  bar.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    bar.setPointerCapture(e.pointerId);
    bar.classList.add("dragging");
    document.body.classList.add("col-resizing");
  });
  bar.addEventListener("pointermove", (e) => {
    if (!bar.hasPointerCapture(e.pointerId)) return;
    const r = view.getBoundingClientRect();
    frac = Math.min(0.9, Math.max(0.1, (r.right - e.clientX) / r.width));
    apply();
  });
  const end = (e) => {
    if (!bar.hasPointerCapture(e.pointerId)) return;
    bar.releasePointerCapture(e.pointerId);
    bar.classList.remove("dragging");
    document.body.classList.remove("col-resizing");
    save();
  };
  bar.addEventListener("pointerup", end);
  bar.addEventListener("pointercancel", end);
  bar.addEventListener("dblclick", () => { frac = 0.5; apply(); save(); });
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
    updateTransport();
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
  embedPending = data.pending;
  if (data.layout !== layout) {
    layout = data.layout;
    build(data.points);
  } else {
    const byId = new Map(data.points.map((p) => [p.id, p]));
    for (const s of sprites) {
      const p = byId.get(s.userData.point.id);
      if (p) s.userData.point = p;
      applyReviewLook(s);
    }
    if (selected) {
      const p = selected.userData.point;
      const nameEl = $("map-selected").querySelector(".name");
      if (nameEl) nameEl.textContent = p.name;
      renderReviewState(p);
    }
  }
  renderProgress();
  renderTagOptions();
  $("map-filter-clear").disabled = !isFiltering();
  const status = $("map-status");
  if (!data.points.length && !data.pending) {
    status.textContent = "No clips yet. Cut some in the Clipper.";
  } else if (data.pending) {
    pollEmbedding(data.pending);
  } else {
    renderCount();
  }
}

function renderCount() {
  if (embedPending || !sprites.length) return;
  const shown = sprites.filter((s) => s.visible).length;
  const hidden = sprites.length - shown;
  $("map-status").textContent = (hidden ? `${shown} of ${sprites.length} clips shown` : `${shown} clip${shown === 1 ? "" : "s"}`)
    + ` · ${method === "tsne" ? "t-SNE" : "PCA"} of CLIP embeddings`;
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
      for (const s of sprites) if (s.material.map === t) emphasize(s);
    });
    tex.colorSpace = THREE.SRGBColorSpace;
    textures.set(url, tex);
  }
  return textures.get(url);
}

// The thumb URL stays the same when a split changes the clip's range.
function thumbTexture(p) {
  return texture(`${p.thumb_url}?v=${p.in_t}-${p.out_t}`);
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
  sprites = points.map((p) => addSprite(p, new THREE.Vector3(p.x * SCALE, p.y * SCALE, p.z * SCALE)));
  hovered = null;
  if (selected) {
    const again = sprites.find((s) => s.userData.point.id === selected.userData.point.id);
    selected = null;
    if (again) select(again, false);
    else clearSelected();
  }
}

function addSprite(p, pos) {
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: thumbTexture(p) }));
  s.position.copy(pos);
  s.userData.point = p;
  fitSprite(s);
  applyReviewLook(s);
  group.add(s);
  return s;
}

// ---------- review ----------

function applyReviewLook(s) {
  const rejected = s.userData.point.review === "rejected";
  s.material.color.set(rejected ? 0xff6b6b : 0xffffff);
  s.material.opacity = rejected ? 0.45 : 1;
  s.visible = passes(s.userData.point);
  if (!s.visible && hovered === s) setHover(null);
}

async function run(fn) {
  if (busy) return;
  busy = true;
  try { await fn(); } finally { busy = false; }
}

// Reviewed clips in the order they were first reviewed (ISO times sort as text),
// leaving out clips the filter hides (but not the selected one, which a review
// may have just hidden).
function history() {
  const key = (s) => s.userData.point.reviewed_at;
  return sprites.filter((s) => key(s) && (s.visible || s === selected)).sort((a, b) =>
    key(a) < key(b) ? -1 : key(a) > key(b) ? 1 : a.userData.point.id - b.userData.point.id);
}

function nearestUnreviewed(from) {
  let best = null, bestD = Infinity;
  for (const s of sprites) {
    if (s === selected || !s.visible || s.userData.point.review != null) continue;
    const d = s.position.distanceToSquared(from);
    if (d < bestD) { best = s; bestD = d; }
  }
  return best;
}

async function goForward() {
  const h = history();
  const i = selected ? h.indexOf(selected) : -1;
  // Went back with ←: → retraces the history before finding new clips.
  if (i >= 0 && i < h.length - 1) { select(h[i + 1]); return; }
  if (selected && selected.userData.point.review == null) await setReview(selected, "kept");
  const next = nearestUnreviewed(selected ? selected.position : controls.target);
  if (next) select(next);
  else toast(isFiltering() ? "No unreviewed clips match the filter" : "Every clip has been reviewed");
}

function goBack() {
  const h = history();
  const i = selected ? h.indexOf(selected) : -1;
  if (i > 0) select(h[i - 1]);
  else if (i === -1 && h.length) select(h[h.length - 1]);
  else toast(h.length ? "Start of the review history" : "Nothing reviewed yet");
}

function needSelected() {
  if (!selected) toast("Select a clip first (click one, or press →)");
  return selected;
}

async function toggleReject() {
  const s = needSelected();
  if (!s) return;
  // Un-rejecting is a decision too, so the clip becomes kept rather than unreviewed.
  await setReview(s, s.userData.point.review === "rejected" ? "kept" : "rejected");
}

async function rejectWith(i) {
  const s = needSelected();
  if (s && reasons[i]) await setReview(s, "rejected", reasons[i]);
}

// The selected clip keeps [in, playhead] and a new clip gets [playhead, out];
// both come back unreviewed. Neither half has a vector yet, so a reload would
// drop both from the map: instead the first half keeps the sprite and the
// second gets one right beside it, where → finds it next. The real layout
// arrives with the next load(). Not emitted as "clips", like setReview.
async function splitSelected() {
  const s = needSelected();
  if (!s) return;
  if (!cur || cur.p.id !== s.userData.point.id) { toast("Only video clips can be split"); return; }
  const p = s.userData.point;
  cur.video.pause();
  const t = cur.video.currentTime;
  const { first, second } = await api.post(`/api/clips/${p.id}/split`, { t });
  s.userData.point = { ...p, ...first, x: p.x, y: p.y, z: p.z };
  s.material.map = thumbTexture(s.userData.point);
  s.material.needsUpdate = true;
  applyReviewLook(s);
  const pos = s.position.clone().add(new THREE.Vector3(0.4, -0.3, 0));
  sprites.push(addSprite({ ...second, x: p.x, y: p.y, z: p.z }, pos));
  select(s, false);
  renderProgress();
  renderCount();
  toast(`Split into ${fmtTime(first.in_t)}–${fmtTime(first.out_t)} and ${fmtTime(second.in_t)}–${fmtTime(second.out_t)}`);
}

// Not emitted as "clips": that would reload the map in the middle of a review.
async function setReview(s, review, reason = null) {
  const p = s.userData.point;
  const out = await api.put(`/api/clips/${p.id}/review`, { review, reason });
  p.review = out.review;
  p.reject_reason = out.reject_reason;
  p.reviewed_at = out.reviewed_at;
  applyReviewLook(s);
  renderProgress();
  renderCount();
  if (s === selected) renderReviewState(p);
}

function renderProgress() {
  const n = sprites.length;
  const reviewed = sprites.filter((s) => s.userData.point.review != null).length;
  const rejected = sprites.filter((s) => s.userData.point.review === "rejected").length;
  $("map-review-progress").textContent = n ? `Reviewed ${reviewed} / ${n} · ${rejected} rejected` : "";
}

function renderReviewState(p) {
  const line = $("map-selected").querySelector(".review-state");
  if (line) {
    line.className = `review-state${p.review ? ` ${p.review}` : ""}`;
    line.textContent = p.review === "rejected" ? `Rejected${p.reject_reason ? ` · ${p.reject_reason}` : ""}`
      : p.review === "kept" ? "Kept" : "";
  }
  renderReasons();
}

async function saveReasons(next) {
  reasons = await api.put("/api/reject-reasons", { reasons: next });
  renderReasons();
}

function renderReasons() {
  const cur = selected?.userData.point;
  const chips = reasons.map((r, i) => el("span", {
    class: `reason${cur?.review === "rejected" && cur.reject_reason === r ? " active" : ""}`,
    title: `Reject the selected clip: ${r}`,
    onclick: () => run(() => rejectWith(i)),
  },
  el("kbd", {}, String(i + 1)), r,
  el("span", {
    class: "x", title: "Remove this reason",
    onclick: (e) => { e.stopPropagation(); saveReasons(reasons.filter((_, j) => j !== i)); },
  }, "×")));
  let input = null;
  if (reasons.length < 9) {
    input = el("input", {
      class: "reason-input", placeholder: "+ reason", maxlength: 64, "aria-label": "Add rejection reason",
      onkeydown: (e) => {
        if (e.key === "Enter" && input.value.trim()) saveReasons([...reasons, input.value]);
        else if (e.key === "Escape") input.blur();
      },
    });
  }
  $("map-reasons").replaceChildren(...chips, input);
}

function clearSelected() {
  const panel = $("map-selected");
  panel.querySelector("video")?.pause();
  cur = null;
  panel.classList.add("empty");
  panel.textContent = "No clip selected.";
  renderReasons();
}

function pick(e) {
  const r = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  // The raycaster doesn't skip invisible objects (hidden rejected clips).
  const hits = raycaster.intersectObjects(sprites.filter((s) => s.visible), false);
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
  panel.querySelector("video")?.pause();
  let media, transport = null;
  if (p.kind === "image") {
    cur = null;
    media = el("img", { src: `/api/sources/${p.source_id}/media`, style: { width: "100%", borderRadius: "6px" } });
  } else {
    [media, transport] = buildPlayer(p);
  }
  panel.replaceChildren(
    media,
    ...(transport ? [transport] : []),
    el("div", { class: "name" }, p.name),
    el("div", { class: "review-state" }),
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
      }, "Open source"),
      ...(p.kind === "image" ? [] : [el("button", {
        title: "Split this clip in two at the playhead (s)",
        onclick: () => run(splitSelected),
      }, "Split at playhead")])),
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
  renderReviewState(p);
  renderLabels(p);
}

// ---------- preview transport ----------

// The video plus its transport row (play button, scrub bar over in→out, time).
// Looping happens in updateTransport, on the render loop.
function buildPlayer(p) {
  const video = el("video", { src: `/api/sources/${p.source_id}/media#t=${p.in_t},${p.out_t}`, muted: true, autoplay: true, playsinline: true });
  video.muted = true;
  const play = el("button", { class: "map-play", title: "Play / pause (space)" }, "▶");
  play.onclick = () => { play.blur(); togglePlay(); };
  video.addEventListener("play", () => (play.textContent = "❚❚"));
  video.addEventListener("pause", () => (play.textContent = "▶"));
  video.addEventListener("click", togglePlay);

  const head = el("div", { class: "head" });
  const scrub = el("div", { class: "map-scrub", title: "Drag to scrub" }, head);
  const seek = (e) => {
    const r = scrub.getBoundingClientRect();
    if (!r.width) return;
    const f = Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1);
    video.currentTime = clampToClip(p, p.in_t + f * (p.out_t - p.in_t));
  };
  scrub.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    scrub.setPointerCapture(e.pointerId);
    video.pause();
    seek(e);
  });
  scrub.addEventListener("pointermove", (e) => scrub.hasPointerCapture(e.pointerId) && seek(e));

  const time = el("span", { class: "mono map-time" });
  cur = { video, p, head, time };
  updateTransport();
  return [video, el("div", { class: "transport map-transport" }, play, scrub, time)];
}

function frameLen() {
  return 1 / (cur?.p.fps || 30);
}

// Inside the clip, and before its last frame so a step never lands past out.
function clampToClip(p, t) {
  return Math.min(Math.max(t, p.in_t), Math.max(p.in_t, p.out_t - 1 / (p.fps || 30)));
}

function togglePlay() {
  if (!cur) return;
  const v = cur.video;
  if (v.paused) v.play().catch(() => {}); else v.pause();
}

function step(dt) {
  const v = cur.video;
  v.pause();
  v.currentTime = clampToClip(cur.p, v.currentTime + dt);
}

// Called every animation frame while the map is showing.
function updateTransport() {
  if (!cur) return;
  const { video: v, p, head, time } = cur;
  if (!v.paused && (v.currentTime >= p.out_t - frameLen() / 2 || v.currentTime < p.in_t - 0.5)) {
    v.currentTime = p.in_t;
  }
  const dur = p.out_t - p.in_t;
  const rel = Math.min(Math.max(v.currentTime - p.in_t, 0), dur);
  head.style.left = `${dur > 0 ? (rel / dur) * 100 : 0}%`;
  time.textContent = `${fmtTime(rel)} / ${fmtTime(dur)}`;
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
