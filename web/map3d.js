// Filter clips: every clip as a thumbnail sprite at its t-SNE (or PCA)
// position in CLIP-embedding space, so clips that look alike sit together.
// 2D (the default) is a flat map you pan and zoom, with thumbnails that keep
// their on-screen size so zooming in pulls a crowded cluster apart; 3D orbits
// round the layout's mean (the origin). Clicking a clip selects it without
// moving the view; → / ← pan the 2D map only when the next clip is near the edge.
// Grid hides the canvas and shows a 3×3 of DOM cells: the selected clip in the
// middle and its 8 nearest clips by CLIP cosine around it, best ranks on the
// edges. Clicking a cell recentres on it; hovering plays it. The 2D layout
// stays loaded underneath, so → still walks it.
//
// Review: → steps to the nearest unreviewed clip (marking the one it leaves as
// kept), ← walks back through the reviewed clips in the order they were first
// reviewed, `x` rejects / un-rejects and 1–9 reject with a named reason.
// `s` splits the selected clip at the playhead, so half of it can be rejected.
// "Nearest" is distance in the layout, so in 2D (and Grid) it is 2D distance.
// With "Review path" ticked (off by default), the path → has taken is drawn
// through the reviewed clips (oldest faintest), with a dashed step to the clip
// → would pick next.
//
// Related: selecting a clip asks the server for its nearest clips by true
// CLIP cosine (not layout distance); they get a ring and a line from the
// selection, the rest can be dimmed, and they are listed in the side panel.
//
// Filter (the bar above the map): length in seconds as a histogram with
// min / max handles, tag, review state and favorites only. Clips that fail it
// are hidden, and → / ← skip them.
//
// Favorites: the heart by the selected clip's name (or on a grid cell), or `f`,
// toggles a clip's favorite. It is independent of review.
//
// Build timeline (toolbar, clips only): a new timeline of the clips the filter
// shows, in the order they were filmed, with a cross-fade at every join
// (POST /api/timelines/from-clips). ⌘/Ctrl-click a clip (or grid cell) to pick
// it instead; with picks, only the shown picks are used. Esc clears them.
//
// Preview: space plays / pauses the selected clip, `,` / `.` step one frame
// and ⇧, / ⇧. one second. Playback loops the clip's in→out range.
//
// Frames (the Clips | Frames toggle): the same map over key frames (motion
// peaks and new-object frames, server/frames.py), each a single CLIP-embedded
// frame. Review works the same way, with its own filter. The side panel is
// framepane.js: a strip of the frames around the selected one with in / out
// handles, and Enter cuts a clip there, keeps the frame and steps on. Points
// tell which subject they are by their fields (isFramePoint), so per-point code
// never depends on the toggle's timing.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { api, $, el, fmtTime, toast } from "./api.js";
import { state, on, emit, addClipToTimeline, buildChronoTimeline } from "./state.js";
import { tagEditor } from "./tags.js";
import { rangeHistogram, roundSig } from "./histfilter.js";
import * as framePane from "./framepane.js";
import { settings as kfSettings, peakParams, objectParams } from "./keyframes.js";

const SCALE = 6;        // unit cube → world units
const SPRITE = 1.2;     // sprite long edge, world units (3D)
const SPRITE_2D = 0.8;  // sprite long edge at zoom 1 (2D)
const VIEW_2D = SCALE * 1.15; // half the visible height of the 2D map at zoom 1
const BG = 0x0d0f12;
const ACCENT = 0xf0a63a;
const ACCENT_2 = 0x3aa0f0;
const PICK = 0x4cc38a; // --in

let renderer, scene, camera, controls, raycaster, group, frame, overlay;
let method = "tsne";
let dims = 2;
let layout = null;      // fingerprint of the fit on screen
let sprites = [];       // THREE.Sprite, each with .userData.point
let hovered = null;
let selected = null;
const picked = new Set(); // clip ids ⌘-clicked for "Build timeline"
let showView = null;      // from app.js
let running = false;
let raf = null;
let statusTimer = null;
let lastZoom = 1;
const textures = new Map();
const loader = new THREE.TextureLoader();
const lineMats = new Set(); // every live LineMaterial, for resolution updates

const DIMS_KEY = "splicebox.mapDims";
const PATH_KEY = "splicebox.mapReviewPath";
const DIM_KEY = "splicebox.mapDim";
const FILTERS_OPEN_KEY = "splicebox.mapFiltersOpen";
const NEIGHBORS_KEY = "splicebox.mapNeighbors";
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : v; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, String(v)); } catch {} },
};
// Grid shows the 2D layout's data as a 3×3 of the selection and its nearest
// clips, so the layout is still loaded (→ walks it) but the canvas is hidden.
let grid = store.get(DIMS_KEY, "2") === "grid";
dims = store.get(DIMS_KEY, "2") === "3" ? 3 : 2;
let showPath = store.get(PATH_KEY, "0") === "1";
let dimOthers = store.get(DIM_KEY, "1") === "1";
let neighborN = Math.min(50, Math.max(1, Number(store.get(NEIGHBORS_KEY, "8")) || 8));

// What the map shows: "clips", or "frames" (key frames, see framepane.js).
const SUBJECT_KEY = "splicebox.mapSubject";
let subject = store.get(SUBJECT_KEY, "clips") === "frames" ? "frames" : "clips";
const isFrames = () => subject === "frames";
// Frame points have a time `t` instead of an in / out range.
const isFramePoint = (p) => p.in_t === undefined;
const apiBase = (p) => (isFramePoint(p) ? "/api/frames" : "/api/clips");

// "Nearest text": the selected clip's closest stock phrases (server/labels.py).
const LABELS_KEY = "splicebox.mapLabels";
let labelOpts = { on: false, n: 5 };
try { labelOpts = { ...labelOpts, ...JSON.parse(localStorage.getItem(LABELS_KEY) || "{}") }; } catch {}
let labelSeq = 0;

// The selected clip's nearest clips by CLIP cosine: { id, list: [{id, score}], pending }.
// The list always holds NEIGHBOR_FETCH clips, so the grid can skip the ones the
// filter hides; rings, lines and the side panel use the first neighborN.
const NEIGHBOR_FETCH = 50;
let neighbors = { id: null, list: [], pending: false };
let neighborIds = new Set();
let neighborSeq = 0;

// Review state lives on each point (review, reject_reason, reviewed_at).
let reasons = [];       // rejection reasons; index i is number key i + 1
let embedPending = 0;   // the status line belongs to the embed poll while > 0
let busy = false;       // a review request is in flight; drop keys until it lands

// Filter: clips that fail it are hidden, and → skips them. Empty bounds are off.
// A still has no real length, so it passes the length test.
// One filter per subject, each saved under its own key.
const FILTER_KEYS = { clips: "splicebox.mapFilter", frames: "splicebox.mapFilter.frames" };
const NO_FILTERS = {
  clips: {
    minSec: "", maxSec: "", tag: "",
    unreviewed: true, kept: true, rejected: true,
    favorites: false,
  },
  frames: {
    minProm: "", maxProm: "", cls: "",
    unreviewed: true, kept: true, rejected: true,
    motion: true, object: true, hideCovered: false,
  },
};
function loadFilter(subj) {
  const f = { ...NO_FILTERS[subj] };
  try {
    // Only keys the bar still has a control for: an old frames or MB bound
    // would otherwise keep filtering with nothing on screen to clear it.
    const saved = JSON.parse(localStorage.getItem(FILTER_KEYS[subj]) || "{}");
    for (const k in f) if (k in saved) f[k] = saved[k];
    // Before the filter existed, hiding rejected clips was its own setting.
    if (subj === "clips" && localStorage.getItem("splicebox.mapShowRejected") === "0"
        && !localStorage.getItem(FILTER_KEYS.clips)) {
      f.rejected = false;
    }
  } catch {}
  return f;
}
const filters = { clips: loadFilter("clips"), frames: loadFilter("frames") };
let filter = filters[subject];
// Controls by filter key; each subject uses the ones its filter has.
const FILTER_INPUTS = {
  minSec: "map-f-min-sec", maxSec: "map-f-max-sec", minProm: "map-f-min-prom", maxProm: "map-f-max-prom",
};
const FILTER_BOXES = {
  unreviewed: "map-f-unreviewed", kept: "map-f-kept", rejected: "map-f-rejected",
  favorites: "map-f-favorites", motion: "map-f-motion", object: "map-f-object", hideCovered: "map-f-covered",
};
const FILTER_SELECTS = { tag: "map-f-tag", cls: "map-f-class" };

// The histograms. `value` is null for points the test doesn't apply to.
const clipSeconds = (p) => (p.kind === "image" ? null : p.duration);
const HISTS = {
  len: { subject: "clips", canvas: "map-h-len", readout: "map-h-len-readout", min: "minSec", max: "maxSec",
    value: clipSeconds, round: (v) => roundSig(v, 2), unit: "s", fmt: (v) => String(roundSig(v, 3)) },
  prom: { subject: "frames", canvas: "map-h-prom", readout: "map-h-prom-readout", min: "minProm", max: "maxProm",
    value: (p) => p.motion_score ?? null, round: (v) => roundSig(v, 2), unit: "", fmt: (v) => String(roundSig(v, 2)) },
};

// Side panel width as a fraction of the view, set by dragging #map-divider.
const SPLIT_KEY = "splicebox.mapSplit";

// The selected clip's preview: { video, p, head, time }, or null for an image
// or no selection.
let cur = null;

export function init(ctx = {}) {
  showView = ctx.showView ?? null;
  const wrap = $("map-canvas-wrap");
  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setClearColor(BG);
  wrap.prepend(renderer.domElement);

  scene = new THREE.Scene();
  group = new THREE.Group();
  overlay = new THREE.Group();
  scene.add(group, overlay);
  raycaster = new THREE.Raycaster();
  setupCamera();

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
    if (hit && (e.metaKey || e.ctrlKey)) togglePick(hit.userData.point);
    else if (hit) select(hit, false); // a click never moves the view
  });
  canvas.addEventListener("dblclick", async (e) => {
    if (e.metaKey || e.ctrlKey) return; // two quick ⌘-clicks pick and unpick
    const hit = pick(e);
    if (!hit || isFramePoint(hit.userData.point)) return;
    const p = hit.userData.point;
    await addClipToTimeline(p.id);
    toast(`Added “${p.name}” to the timeline`);
  });

  initToolbar();
  applyMode();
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
  num.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === "Escape") num.blur(); });

  const relN = $("map-related-n");
  relN.value = String(neighborN);
  relN.addEventListener("change", () => {
    const n = Math.round(Number(relN.value));
    neighborN = Number.isFinite(n) ? Math.min(50, Math.max(1, n)) : 8;
    relN.value = String(neighborN);
    store.set(NEIGHBORS_KEY, neighborN);
    setNeighborIds();
    refresh();
  });
  relN.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === "Escape") relN.blur(); });

  initFilter();
  on("tags", () => { renderTagOptions(); applyFilter(); });
  $("map-review-reset").onclick = async () => {
    $("map-review-reset").blur();
    const noun = isFrames() ? "frame" : "clip";
    const out = await api.post(`/api/${subject}/review/reset`);
    for (const s of sprites) {
      const p = s.userData.point;
      if (p.review === "kept") { p.review = null; p.reviewed_at = null; }
    }
    renderProgress();
    if (selected) renderReviewState(selected.userData.point);
    refresh();
    toast(`${out.cleared} kept ${noun}${out.cleared === 1 ? "" : "s"} marked unreviewed`);
  };
  api.get("/api/reject-reasons").then((r) => { reasons = r; renderReasons(); });
  clearSelected();
}

export function onKey(e) {
  // The frame pane's own keys: playback, in / out, Enter to cut a clip.
  if (selected && isFramePoint(selected.userData.point) && framePane.onKey(e)) return;
  if (e.key === "Escape" && picked.size) {
    e.preventDefault();
    clearPicks();
    return;
  }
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
  } else if ((e.key === "s" || e.key === "S") && !isFrames()) {
    e.preventDefault();
    run(splitSelected);
  } else if ((e.key === "f" || e.key === "F") && !isFrames()) {
    e.preventDefault();
    if (selected) run(() => toggleFavorite(selected));
  } else if (/^[1-9]$/.test(e.key) && Number(e.key) <= reasons.length) {
    e.preventDefault();
    run(() => rejectWith(Number(e.key) - 1));
  }
}

// ---------- toolbar ----------

// A focused input, select or checkbox counts as typing (isTyping), which would
// swallow the review keys, so each control lets go of focus once it's used.
function initToolbar() {
  const segs = (id, attr, current, pick) => {
    const buttons = document.querySelectorAll(`#${id} button`);
    for (const b of buttons) {
      b.classList.toggle("active", b.dataset[attr] === String(current));
      b.onclick = () => {
        b.blur();
        for (const o of buttons) o.classList.toggle("active", o === b);
        pick(b.dataset[attr]);
      };
    }
  };
  segs("map-subject", "subject", subject, setSubject);
  $("map-build").onclick = () => buildTimeline();
  $("map-picks-clear").onclick = () => clearPicks();
  segs("map-method", "method", method, (m) => { method = m; load(); });
  segs("map-dims", "dims", grid ? "grid" : dims, (d) => {
    const nextGrid = d === "grid";
    const nextDims = d === "3" ? 3 : 2;
    if (nextGrid === grid && nextDims === dims) return;
    store.set(DIMS_KEY, d);
    grid = nextGrid;
    if (nextDims !== dims) {
      dims = nextDims;
      setupCamera();
      applyMode();
      load();
    } else {
      // 2D ↔ grid: the same layout and camera, so only what is drawn changes.
      applyMode();
      refresh();
      renderCount();
      if (!grid && selected) focusOn(selected);
    }
  });

  const toggle = $("map-filters-toggle");
  const panel = $("map-filters");
  panel.hidden = store.get(FILTERS_OPEN_KEY, "1") !== "1";
  toggle.onclick = () => {
    toggle.blur();
    panel.hidden = !panel.hidden;
    store.set(FILTERS_OPEN_KEY, panel.hidden ? "0" : "1");
    renderFilterBadge();
    drawHists();
  };
  new ResizeObserver(() => drawHists()).observe(panel);

  const box = (id, value, set) => {
    const b = $(id);
    b.checked = value;
    b.addEventListener("change", () => { b.blur(); set(b.checked); });
  };
  box("map-path-on", showPath, (v) => { showPath = v; store.set(PATH_KEY, v ? "1" : "0"); renderOverlay(); });
  box("map-dim-on", dimOthers, (v) => { dimOthers = v; store.set(DIM_KEY, v ? "1" : "0"); refresh(); });
  initFind();
}

// Clips ↔ Frames: a different set of points, filter and side panel; the
// camera, method and dims stay.
function setSubject(v) {
  if (v === subject) return;
  subject = v;
  store.set(SUBJECT_KEY, v);
  picked.clear();
  filter = filters[subject];
  clearSelected();
  layout = null;
  build([]);
  syncFilterControls();
  renderProgress();
  applyMode();
  $("map-status").textContent = "";
  load();
}

// ---------- find frames in every video ----------

let libraryTimer = null;

function initFind() {
  const pop = $("map-find-pop");
  $("map-find").onclick = () => {
    pop.hidden = !pop.hidden;
    if (pop.hidden) return;
    $("map-find-stride").value = $("motion-stride").value || "5";
    api.get("/api/detect/available").then((d) => {
      $("map-find-detect").disabled = !d.available;
      $("map-find-detect-hint").textContent = d.available
        ? `${d.model}; runs once per video and is reused after that.` : d.hint;
    });
  };
  $("map-find-cancel").onclick = () => { pop.hidden = true; };
  $("map-find-go").onclick = async () => {
    const stride = Math.min(30, Math.max(1, Math.round(Number($("map-find-stride").value)) || 5));
    const s = kfSettings();
    const detectInfo = await api.get("/api/detect/available");
    const st = await api.post("/api/frames/extract-all", {
      motion: peakParams(s, stride),
      detect: $("map-find-detect").checked && detectInfo.available,
      objects: objectParams(s, detectInfo.classes),
    });
    pop.hidden = true;
    pollLibrary(st);
  };
}

// The library job's progress owns the status line while it runs.
let libraryWasRunning = false;

async function pollLibrary(st) {
  clearTimeout(libraryTimer);
  st ??= await api.get("/api/frames/extract-all");
  if (st.state === "queued" || st.state === "running") {
    libraryWasRunning = true;
    if (isFrames()) {
      $("map-status").textContent = `Finding frames… ${st.done} / ${st.total} videos`
        + `${st.current ? ` · ${st.current}` : ""}${st.phase ? ` · ${st.phase}` : ""}`;
    }
    if (running) libraryTimer = setTimeout(() => pollLibrary(), 1000);
    return;
  }
  if (!libraryWasRunning) return;
  libraryWasRunning = false;
  if (st.state === "done") {
    const failed = st.errors.length;
    toast(`Found ${st.added} new key frame${st.added === 1 ? "" : "s"}`
      + `${failed ? ` · ${failed} video(s) failed: ${st.errors[0]}` : ""}`, failed > 0);
  } else if (st.state === "error") {
    toast(`Finding frames failed: ${st.error}`, true);
  }
  if (isFrames() && running) load();
}

// ---------- camera ----------

// 2D: an orthographic camera looking down -z, pan and zoom only. 3D: orbit.
function setupCamera() {
  controls?.dispose();
  if (frame) { scene.remove(frame); frame.geometry.dispose(); frame.material.dispose(); }
  const canvas = renderer.domElement;
  if (dims === 2) {
    camera = new THREE.OrthographicCamera(-VIEW_2D, VIEW_2D, VIEW_2D, -VIEW_2D, 0.1, 100);
    camera.position.set(0, 0, 30);
    controls = new OrbitControls(camera, canvas);
    controls.enableRotate = false;
    controls.screenSpacePanning = true;
    controls.zoomToCursor = true;
    controls.mouseButtons = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
    controls.touches = { ONE: THREE.TOUCH.PAN, TWO: THREE.TOUCH.DOLLY_PAN };
    frame = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.PlaneGeometry(SCALE * 2.1, SCALE * 2.1)),
      new THREE.LineBasicMaterial({ color: 0x2a2f37 }),
    );
    frame.position.z = -0.5;
  } else {
    camera = new THREE.PerspectiveCamera(50, 1, 0.1, 200);
    camera.position.set(9, 6, 11);
    controls = new OrbitControls(camera, canvas);
    frame = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(SCALE * 2, SCALE * 2, SCALE * 2)),
      new THREE.LineBasicMaterial({ color: 0x2a2f37 }),
    );
  }
  controls.enableDamping = true;
  controls.dampingFactor = 0.1;
  controls.addEventListener("change", onViewChange);
  scene.add(frame);
  lastZoom = camera.zoom;
  resize();
}

const HELP = {
  2: "Drag to pan, scroll to zoom. Click a clip to preview it; double-click to add it to the timeline. ⌘-click to pick it for Build timeline.",
  3: "Drag to orbit round the middle of the layout, scroll to zoom, right-drag to pan. Click a clip to preview it; double-click to add it to the timeline. ⌘-click to pick it for Build timeline.",
  grid: "Click a clip to center it, hover to play it; double-click to add it to the timeline. ⌘-click to pick it for Build timeline.",
  frames: "Each point is one key frame. Select one, set in / out on the strip of frames around it, and press Enter to cut a clip and move on.",
};

// Canvas or grid, and the toolbar controls that only mean something on the canvas.
// The grid ranks by CLIP cosine, so t-SNE / PCA don't apply to it.
function applyMode() {
  renderer.domElement.style.display = grid ? "none" : "";
  $("map-grid").hidden = !grid;
  $("map-method").hidden = grid;
  for (const id of ["map-path-on", "map-dim-on"]) $(id).disabled = grid;
  $("map-help").textContent = HELP[grid ? "grid" : dims] + (isFrames() ? ` ${HELP.frames}` : "");
  $("map-find-wrap").hidden = !isFrames();
  $("map-related-title").textContent = isFrames() ? "Related frames" : "Related clips";
  if (!isFrames()) $("map-find-pop").hidden = true;
  for (const n of document.querySelectorAll("#view-map [data-only]")) n.hidden = n.dataset.only !== subject;
  setHover(null);
  if (!grid) stopGridVideos();
}

// 2D thumbnails keep their on-screen size, so a zoom refits every sprite.
function onViewChange() {
  if (dims !== 2 || camera.zoom === lastZoom) return;
  lastZoom = camera.zoom;
  for (const s of sprites) emphasize(s);
  renderOverlay();
}

function spriteSize() {
  return dims === 2 ? SPRITE_2D / camera.zoom : SPRITE;
}

// Bring a sprite into view while stepping with → / ←. 2D pans only when it is
// near the edge, so the path stays readable. 3D leaves the orbit centre at the
// layout's mean (the origin): the user turns the view, not the selection.
function focusOn(s) {
  if (dims === 3) return;
  const ndc = s.position.clone().project(camera);
  if (Math.abs(ndc.x) < 0.75 && Math.abs(ndc.y) < 0.75) return;
  const d = new THREE.Vector3(s.position.x - controls.target.x, s.position.y - controls.target.y, 0);
  controls.target.add(d);
  camera.position.add(d);
}

// ---------- filter ----------

function initFilter() {
  for (const [k, id] of Object.entries(FILTER_INPUTS)) {
    const input = $(id);
    input.addEventListener("input", () => { filter[k] = input.value.trim(); applyFilter(); });
    input.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === "Escape") input.blur(); });
  }
  for (const [k, id] of Object.entries(FILTER_BOXES)) {
    const box = $(id);
    box.addEventListener("change", () => { box.blur(); filter[k] = box.checked; applyFilter(); });
  }
  for (const [k, id] of Object.entries(FILTER_SELECTS)) {
    const sel = $(id);
    sel.addEventListener("change", () => { sel.blur(); filter[k] = sel.value; applyFilter(); });
  }
  for (const h of Object.values(HISTS)) {
    h.ctl = rangeHistogram({
      canvas: $(h.canvas),
      round: h.round,
      onChange: (which, v) => {
        const k = which === "lo" ? h.min : h.max;
        filter[k] = v == null ? "" : String(v);
        $(FILTER_INPUTS[k]).value = filter[k];
        applyFilter();
      },
    });
  }
  $("map-filter-clear").onclick = () => {
    $("map-filter-clear").blur();
    filter = filters[subject] = { ...NO_FILTERS[subject] };
    syncFilterControls();
    applyFilter();
  };
  syncFilterControls();
}

// Every control shows the current subject's filter.
function syncFilterControls() {
  for (const [k, id] of Object.entries(FILTER_INPUTS)) if (k in filter) $(id).value = filter[k];
  for (const [k, id] of Object.entries(FILTER_BOXES)) if (k in filter) $(id).checked = !!filter[k];
  renderTagOptions();
}

function bound(v) {
  const n = v === "" ? NaN : Number(v);
  return Number.isFinite(n) ? n : null;
}

function inRange(v, lo, hi) {
  const a = bound(lo), b = bound(hi);
  return !((a != null && v < a) || (b != null && v > b));
}

// One predicate per filter, so each histogram can show the points that pass
// every filter but its own.
const TESTS = {
  clips: {
    review: (p) => filter[p.review ?? "unreviewed"],
    tag: (p) => !filter.tag || (p.tags ?? []).includes(filter.tag),
    fav: (p) => !filter.favorites || !!p.favorite,
    len: (p) => { const t = clipSeconds(p); return t == null || inRange(t, filter.minSec, filter.maxSec); },
  },
  frames: {
    review: (p) => filter[p.review ?? "unreviewed"],
    // With both kinds ticked everything shows, even a reviewed frame whose
    // detector no longer flags it.
    flag: (p) => (filter.motion && filter.object)
      || (filter.motion && p.motion_score != null) || (filter.object && (p.objects?.length ?? 0) > 0),
    cls: (p) => !filter.cls || (p.objects ?? []).includes(filter.cls),
    covered: (p) => !filter.hideCovered || !p.covered,
    prom: (p) => p.motion_score == null || inRange(p.motion_score, filter.minProm, filter.maxProm),
  },
};

function passes(p, except = null) {
  const tests = TESTS[subject];
  for (const k in tests) if (k !== except && !tests[k](p)) return false;
  return true;
}

function activeFilters() {
  const no = NO_FILTERS[subject];
  let n = 0;
  for (const [a, b] of [["minSec", "maxSec"], ["minProm", "maxProm"]]) {
    if (a in filter && (bound(filter[a]) != null || bound(filter[b]) != null)) n++;
  }
  if (["unreviewed", "kept", "rejected"].some((k) => !filter[k])) n++;
  if (filter.motion === false || filter.object === false) n++;
  for (const k of ["tag", "cls", "favorites", "hideCovered"]) if (k in filter && filter[k] !== no[k]) n++;
  return n;
}

const isFiltering = () => activeFilters() > 0;

function applyFilter() {
  try { localStorage.setItem(FILTER_KEYS[subject], JSON.stringify(filter)); } catch {}
  refresh();
  renderCount();
}

function renderFilterBadge() {
  const n = activeFilters();
  const t = $("map-filters-toggle");
  t.textContent = `Filters${n ? ` · ${n} on` : ""} ${$("map-filters").hidden ? "▾" : "▴"}`;
  t.classList.toggle("filtering", n > 0);
  $("map-filter-clear").disabled = !n;
}

function drawHists() {
  renderFilterBadge();
  if ($("map-filters").hidden) return;
  const points = sprites.map((s) => s.userData.point);
  for (const [key, h] of Object.entries(HISTS)) {
    if (h.subject !== subject) continue;
    const all = [], passing = [];
    for (const p of points) {
      const v = h.value(p);
      if (v == null) continue;
      all.push(v);
      if (passes(p, key)) passing.push(v);
    }
    const lo = bound(filter[h.min]), hi = bound(filter[h.max]);
    h.ctl.draw(all, passing, lo, hi);
    const range = lo == null && hi == null ? "any"
      : lo == null ? `≤ ${h.fmt(hi)}` : hi == null ? `≥ ${h.fmt(lo)}` : `${h.fmt(lo)}–${h.fmt(hi)}`;
    const kept = passing.filter((v) => (lo == null || v >= lo) && (hi == null || v <= hi)).length;
    $(h.readout).textContent = `${range} ${h.unit} · ${kept} / ${all.length}`;
  }
}

// Tags (clips) or object classes (frames) on the points in the map, plus the
// chosen one so it never vanishes from the list.
function renderTagOptions() {
  const [key, field] = isFrames() ? ["cls", "objects"] : ["tag", "tags"];
  const names = new Set(sprites.flatMap((s) => s.userData.point[field] ?? []));
  if (filter[key]) names.add(filter[key]);
  $(FILTER_SELECTS[key]).replaceChildren(
    el("option", { value: "" }, "All"),
    ...[...names].sort().map((t) => el("option", { value: t, selected: t === filter[key] }, t)),
  );
}

// ---------- layout ----------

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
    if (grid) loopGridVideos();
    else renderer.render(scene, camera);
    updateTransport();
    framePane.tick();
    raf = requestAnimationFrame(loop);
  };
  loop();
  pollLibrary();
}

export function hide() {
  running = false;
  cancelAnimationFrame(raf);
  clearTimeout(statusTimer);
  clearTimeout(libraryTimer);
  const v = $("map-selected").querySelector("video");
  v?.pause();
  framePane.stop();
  stopGridVideos();
}

function resize() {
  const wrap = $("map-canvas-wrap");
  const w = wrap.clientWidth, h = wrap.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  renderer.domElement.style.width = "100%";
  renderer.domElement.style.height = "100%";
  if (camera.isOrthographicCamera) {
    const a = w / h;
    camera.left = -VIEW_2D * a;
    camera.right = VIEW_2D * a;
    camera.top = VIEW_2D;
    camera.bottom = -VIEW_2D;
  } else {
    camera.aspect = w / h;
  }
  camera.updateProjectionMatrix();
  for (const m of lineMats) m.resolution.set(w, h);
}

async function load() {
  clearTimeout(statusTimer);
  const want = subject;
  const data = await api.get(`/api/${want}/map?method=${method}&dims=${dims}`);
  // The toggles moved on while this was in flight; the newer load wins.
  if (subject !== want || data.method !== method || data.dims !== dims) return;
  embedPending = data.pending;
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
      const p = selected.userData.point;
      const nameEl = $("map-selected").querySelector(".name > span");
      if (nameEl) nameEl.textContent = p.name;
      renderReviewState(p);
      renderFavorite(p);
    }
    refresh();
  }
  renderProgress();
  renderTagOptions();
  const status = $("map-status");
  if (!data.points.length && !data.pending) {
    status.textContent = isFrames()
      ? "No key frames yet. Find them in the Clipper's motion panel, or with “Find frames…”."
      : "No clips yet. Cut some in the Clipper.";
  } else if (data.pending) {
    pollEmbedding(data.pending);
  } else {
    renderCount();
  }
}

function renderCount() {
  renderBuild();
  if (embedPending || !sprites.length) return;
  const shown = sprites.filter((s) => s.visible).length;
  $("map-status").textContent = `${shown} of ${sprites.length} shown`;
}

// ---------- build a timeline from picked or shown clips ----------

// The clips "Build timeline" would use: the shown picks, or with none picked,
// every shown clip.
function buildIds() {
  const shown = sprites.filter((s) => s.visible && !isFramePoint(s.userData.point));
  const picks = shown.filter((s) => picked.has(s.userData.point.id));
  return { ids: (picked.size ? picks : shown).map((s) => s.userData.point.id), picking: picked.size > 0 };
}

function renderBuild() {
  const btn = $("map-build");
  const { ids, picking } = buildIds();
  btn.textContent = `Build timeline from ${ids.length} ${picking ? "picked" : "shown"}`;
  btn.disabled = !ids.length || embedPending;
  btn.title = picking
    ? "A new timeline of the picked clips the filter shows, in the order they were filmed, with cross-fades"
    : "A new timeline of every clip the filter shows, in the order they were filmed, with cross-fades. ⌘-click clips to pick a few instead.";
  $("map-picks-clear").hidden = !picking;
}

function togglePick(p) {
  if (isFramePoint(p)) return;
  if (picked.has(p.id)) picked.delete(p.id); else picked.add(p.id);
  for (const s of sprites) emphasize(s);
  renderOverlay();
  renderGrid();
  renderBuild();
}

function clearPicks() {
  picked.clear();
  for (const s of sprites) emphasize(s);
  renderOverlay();
  renderGrid();
  renderBuild();
}

async function buildTimeline() {
  const { ids } = buildIds();
  if (!ids.length) return;
  const btn = $("map-build");
  btn.disabled = true;
  try {
    const tl = await buildChronoTimeline(ids);
    toast(`Built “${tl.name}” from ${tl.items.length} clip${tl.items.length === 1 ? "" : "s"}`);
    picked.clear();
    if (showView) showView("timeline");
    else { for (const s of sprites) emphasize(s); renderOverlay(); renderGrid(); }
  } finally {
    renderBuild();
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
    status.textContent = `Embedding ${isFrames() ? "frames and clips" : "clips"}… ${s.done} / ${s.total}`;
  } else {
    const noun = isFrames() ? "frame" : "clip";
    status.textContent = `Embedding ${pending} ${noun}${pending === 1 ? "" : "s"}…`;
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
function thumbUrl(p) {
  return isFramePoint(p) ? p.thumb_url : `${p.thumb_url}?v=${p.in_t}-${p.out_t}`;
}

function thumbTexture(p) {
  return texture(thumbUrl(p));
}

// Tooltip and caption text for a point.
function describe(p) {
  if (!isFramePoint(p)) return `${p.name} · ${p.duration.toFixed(1)} s`;
  return [p.name, p.objects?.length ? p.objects.join(", ") : null, p.covered ? "in a clip" : null]
    .filter(Boolean).join(" · ");
}

// The range a hover preview loops: a clip's in→out, a frame's suggested range.
function rangeOf(p) {
  if (!isFramePoint(p)) return [p.in_t, p.out_t];
  return [p.hint_in ?? Math.max(0, p.t - 1.5), p.hint_out ?? p.t + 1.5];
}

function fitSprite(s, k = 1) {
  const img = s.material.map?.image;
  const aspect = img && img.width ? img.width / img.height : 16 / 9;
  const size = spriteSize();
  const w = aspect >= 1 ? size : size * aspect;
  const h = aspect >= 1 ? size / aspect : size;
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
  refresh();
}

function addSprite(p, pos) {
  // No depth writes: sprites are transparent, so three.js already draws them
  // back to front, and renderOrder alone then lifts the selection, its
  // neighbours and the path over everything (in 3D a faded clip in front
  // would otherwise still hide them).
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: thumbTexture(p), depthWrite: false }));
  s.position.copy(pos);
  s.userData.point = p;
  fitSprite(s);
  applyReviewLook(s);
  group.add(s);
  return s;
}

const spriteFor = (id) => sprites.find((s) => s.userData.point.id === id) ?? null;

// ---------- look: review state, filter, focus ----------

// Every clip's visibility, opacity and size, then the overlay and histograms.
// Called whenever review state, the filter, the selection or its neighbours change.
function refresh() {
  for (const s of sprites) { applyReviewLook(s); emphasize(s); }
  renderOverlay();
  drawHists();
  renderRelated();
  renderGrid();
}

function focusing() {
  return dimOthers && selected && neighbors.id === selected.userData.point.id && !neighbors.pending;
}

function applyReviewLook(s) {
  const p = s.userData.point;
  const rejected = p.review === "rejected";
  const faded = focusing() && s !== selected && !neighborIds.has(p.id);
  s.material.color.set(rejected ? 0xff6b6b : 0xffffff);
  s.material.opacity = (rejected ? 0.45 : 1) * (faded ? 0.22 : 1);
  s.visible = passes(p);
  if (!s.visible && hovered === s) setHover(null);
}

function emphasize(s) {
  if (!s) return;
  const related = neighborIds.has(s.userData.point.id);
  const lifted = related || picked.has(s.userData.point.id);
  fitSprite(s, s === selected ? 1.6 : s === hovered ? 1.3 : related ? 1.15 : 1);
  s.renderOrder = s === selected || s === hovered ? 2 : lifted ? 1 : 0;
  const o = s.userData.outline;
  if (o) {
    const pad = spriteSize() * 0.12;
    o.position.copy(s.position);
    o.scale.set(s.scale.x + pad, s.scale.y + pad, 1);
    o.renderOrder = s.renderOrder - 0.5;
    o.visible = s.visible;
  }
}

function lineMaterial(opts) {
  const m = new LineMaterial({ linewidth: 2, transparent: true, depthWrite: false, ...opts });
  const wrap = $("map-canvas-wrap");
  m.resolution.set(wrap.clientWidth || 1, wrap.clientHeight || 1);
  lineMats.add(m);
  return m;
}

function lerpColor(t, from, to) {
  return new THREE.Color(from).lerp(new THREE.Color(to), t);
}

// Rings round the selection, its neighbours and the picked clips, lines to the
// neighbours, the review path and the dashed next step. Rebuilt from scratch:
// it is small. A clip gets one ring: selection over pick over neighbour.
// Draw order (renderOrder): clips 0 < lines 0.25 < neighbour and pick rings 0.5
// < neighbours and picks 1 < selection ring 1.5 < selection and hovered clip 2.
function renderOverlay() {
  for (const s of sprites) delete s.userData.outline;
  for (const o of [...overlay.children]) {
    overlay.remove(o);
    if (!o.isSprite) o.geometry.dispose(); // sprites share one geometry
    lineMats.delete(o.material);
    o.material.dispose();
  }
  const at = (s) => [s.position.x, s.position.y, s.position.z];

  if (showPath) renderPath(at);

  const ring = (s, color) => {
    if (s.userData.outline) {
      s.userData.outline.material.color.set(color);
      return;
    }
    const o = new THREE.Sprite(new THREE.SpriteMaterial({ color, depthWrite: false }));
    s.userData.outline = o;
    overlay.add(o);
    emphasize(s);
  };
  const ringPicks = () => {
    for (const s of sprites) if (s.visible && picked.has(s.userData.point.id)) ring(s, PICK);
  };
  if (!selected) { ringPicks(); return; }
  if (neighbors.id !== selected.userData.point.id) { ringPicks(); ring(selected, ACCENT); return; }

  const positions = [], colors = [];
  const list = related();
  const n = list.length;
  list.forEach((nb, i) => {
    const s = spriteFor(nb.id);
    if (!s || !s.visible) return;
    ring(s, ACCENT_2);
    positions.push(...at(selected), ...at(s));
    const c = lerpColor(n > 1 ? (0.65 * i) / (n - 1) : 0, ACCENT_2, BG);
    colors.push(c.r, c.g, c.b, c.r, c.g, c.b);
  });
  if (positions.length) {
    const g = new LineSegmentsGeometry();
    g.setPositions(positions);
    g.setColors(colors);
    const lines = new LineSegments2(g, lineMaterial({ vertexColors: true, linewidth: 1.5, opacity: 0.8 }));
    lines.renderOrder = 0.25;
    overlay.add(lines);
  }
  ringPicks();
  ring(selected, ACCENT);
}

// The reviewed clips in review order, faint → bright, then a dashed step to
// wherever → goes next.
function renderPath(at) {
  const h = history();
  if (h.length >= 2) {
    const positions = [], colors = [];
    h.forEach((s, i) => {
      positions.push(...at(s));
      const c = lerpColor(0.2 + (0.8 * i) / (h.length - 1), BG, ACCENT);
      colors.push(c.r, c.g, c.b);
    });
    const g = new LineGeometry();
    g.setPositions(positions);
    g.setColors(colors);
    const line = new Line2(g, lineMaterial({ vertexColors: true, linewidth: 2.5 }));
    line.renderOrder = 0.25;
    overlay.add(line);
  }
  const next = selected && peekForward();
  if (next) {
    const g = new LineGeometry();
    g.setPositions([...at(selected), ...at(next)]);
    const k = dims === 2 ? 1 / camera.zoom : 1;
    const line = new Line2(g, lineMaterial({
      color: ACCENT, linewidth: 2, dashed: true, dashSize: 0.18 * k, gapSize: 0.12 * k, opacity: 0.9,
    }));
    line.computeLineDistances();
    line.renderOrder = 0.25;
    overlay.add(line);
  }
}

// ---------- review ----------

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

// Where → goes from here, without going there: after ← it retraces the
// history; otherwise the nearest unreviewed clip.
function peekForward() {
  const h = history();
  const i = selected ? h.indexOf(selected) : -1;
  if (i >= 0 && i < h.length - 1) return h[i + 1];
  return nearestUnreviewed(selected ? selected.position : controls.target);
}

async function goForward() {
  const next = peekForward();
  if (selected && selected.userData.point.review == null) await setReview(selected, "kept");
  if (next) select(next);
  else {
    const noun = isFrames() ? "frame" : "clip";
    toast(isFiltering() ? `No unreviewed ${noun}s match the filter` : `Every ${noun} has been reviewed`);
  }
}

function goBack() {
  const h = history();
  const i = selected ? h.indexOf(selected) : -1;
  if (i > 0) select(h[i - 1]);
  else if (i === -1 && h.length) select(h[h.length - 1]);
  else toast(h.length ? "Start of the review history" : "Nothing reviewed yet");
}

function needSelected() {
  if (!selected) toast(`Select a ${isFrames() ? "frame" : "clip"} first (click one, or press →)`);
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
  const off = spriteSize() * 0.4;
  const pos = s.position.clone().add(new THREE.Vector3(off, -off * 0.75, 0));
  sprites.push(addSprite({ ...second, x: p.x, y: p.y, z: p.z }, pos));
  select(s, false);
  renderProgress();
  renderCount();
  toast(`Split into ${fmtTime(first.in_t)}–${fmtTime(first.out_t)} and ${fmtTime(second.in_t)}–${fmtTime(second.out_t)}`);
}

// Not emitted as "clips": that would reload the map in the middle of a review.
async function setReview(s, review, reason = null) {
  const p = s.userData.point;
  const out = await api.put(`${apiBase(p)}/${p.id}/review`, { review, reason });
  p.review = out.review;
  p.reject_reason = out.reject_reason;
  p.reviewed_at = out.reviewed_at;
  refresh();
  renderProgress();
  renderCount();
  if (s === selected) renderReviewState(p);
}

// Favoriting is independent of review. Like setReview, not emitted as "clips".
async function toggleFavorite(s) {
  const p = s.userData.point;
  const out = await api.put(`/api/clips/${p.id}/favorite`, { favorite: !p.favorite });
  p.favorite = out.favorite;
  refresh();
  renderCount();
  if (s === selected) renderFavorite(p);
}

// ♥ / ♡ on a heart button, for the side panel and the grid cells.
function setHeart(btn, on) {
  btn.textContent = on ? "♥" : "♡";
  btn.classList.toggle("on", on);
  btn.setAttribute("aria-pressed", String(on));
  btn.title = on ? "Unfavorite (f)" : "Favorite (f)";
}

function renderFavorite(p) {
  const btn = $("map-selected").querySelector(".name .fav");
  if (btn) setHeart(btn, !!p.favorite);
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
      : p.review === "kept" ? "Kept" : "Unreviewed";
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
  framePane.stop();
  cur = null;
  selected = null;
  neighbors = { id: null, list: [], pending: false };
  neighborIds = new Set();
  ++neighborSeq;
  ++labelSeq;
  panel.classList.add("empty");
  panel.replaceChildren(`No ${isFrames() ? "frame" : "clip"} selected. Click one, or press `, el("kbd", {}, "→"), ".");
  $("map-labels").replaceChildren();
  renderReasons();
  refresh();
}

function pick(e) {
  const r = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  // The raycaster doesn't skip invisible objects (hidden rejected clips).
  const hits = raycaster.intersectObjects(sprites.filter((s) => s.visible), false);
  return hits[0]?.object ?? null;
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
  tip.textContent = describe(p);
  tip.style.left = `${e.clientX - r.left + 14}px`;
  tip.style.top = `${e.clientY - r.top + 10}px`;
  tip.hidden = false;
}

function select(s, retarget = true) {
  const prev = selected;
  selected = s;
  emphasize(prev);
  emphasize(s);
  if (retarget) focusOn(s);
  showSelected(s.userData.point);
  loadNeighbors(s.userData.point);
}

// ---------- related clips ----------

// `quiet` re-checks a pending clip without clearing what is on screen.
async function loadNeighbors(p, quiet = false) {
  const seq = ++neighborSeq;
  if (!quiet) {
    neighbors = { id: p.id, list: [], pending: true };
    neighborIds = new Set();
    refresh();
  }
  let data;
  try {
    data = await api.get(`${apiBase(p)}/${p.id}/neighbors?n=${NEIGHBOR_FETCH}`);
  } catch (err) {
    if (seq === neighborSeq) $("map-related").replaceChildren(el("div", { class: "hint" }, `Related clips failed: ${err.message}`));
    return;
  }
  if (seq !== neighborSeq) return;
  if (data.pending) {
    neighbors = { id: p.id, list: [], pending: true };
    renderRelated();
    // The server has started the embed job; check again until it lands.
    setTimeout(() => {
      if (seq === neighborSeq && state.view === "map" && selected?.userData.point.id === p.id) loadNeighbors(p, true);
    }, 2000);
    return;
  }
  neighbors = { id: p.id, list: data.neighbors, pending: false };
  setNeighborIds();
  refresh();
}

// The first neighborN of the fetched neighbours: the ones with rings, lines
// and a place in the side panel.
function related() {
  return neighbors.list.slice(0, neighborN);
}

function setNeighborIds() {
  neighborIds = new Set(related().map((n) => n.id));
}

function renderRelated() {
  const box = $("map-related");
  if (!selected) { box.replaceChildren(el("div", { class: "hint" }, "Select a clip to see the clips most like it.")); return; }
  if (neighbors.id !== selected.userData.point.id || neighbors.pending) {
    box.replaceChildren(el("div", { class: "hint" }, neighbors.pending && neighbors.id === selected.userData.point.id
      ? "Waiting for this embedding…" : "Finding related…"));
    return;
  }
  if (!neighbors.list.length) { box.replaceChildren(el("div", { class: "hint" }, "Nothing else is embedded yet.")); return; }
  box.replaceChildren(...related().map((nb) => {
    const s = spriteFor(nb.id);
    if (!s) return null; // embedded since the map loaded
    const p = s.userData.point;
    return el("div", {
      class: `rel${s.visible ? "" : " hidden"}${p.review ? ` ${p.review}` : ""}`,
      title: s.visible ? `${describe(p)} · cosine ${nb.score.toFixed(3)}` : `${p.name} (hidden by the filter)`,
      onclick: () => { if (s.visible) select(s, false); },
    },
    el("img", { src: thumbUrl(p), alt: "", loading: "lazy" }),
    el("div", { class: "meta" }, el("span", { class: "nm" }, p.name), el("span", { class: "score mono" }, nb.score.toFixed(2))));
  }));
}

// ---------- grid ----------

// The selection in the middle cell and its GRID_N nearest clips by CLIP
// cosine around it, skipping clips the filter hides. Cells are row-major 0–8
// with the selection in 4: ranks 1–4 take the edges (top, right, bottom,
// left), 5–8 the corners (top-right, then clockwise).
const GRID_N = 8;
const SLOTS = [1, 5, 7, 3, 2, 8, 6, 0];
let gridCells = null;   // 9 × { root, key, s, p, video }, kept while a clip is selected
let gridClicked = null; // the point a click picked, so a double-click adds that one
                        // even though the first click has already recentred the grid

function renderGrid() {
  if (!grid) return;
  const box = $("map-grid");
  if (!selected) {
    stopGridVideos();
    gridCells = null;
    box.replaceChildren(el("div", { class: "hint grid-empty" },
      "No clip selected. Press ", el("kbd", {}, "→"), " for the nearest unreviewed clip, or pick one in 2D."));
    return;
  }
  if (!gridCells) {
    gridCells = Array.from({ length: 9 }, () => gridCell());
    box.replaceChildren(...gridCells.map((c) => c.root));
  }
  const items = Array(9).fill(null);
  items[4] = { s: selected, score: null };
  if (neighbors.id === selected.userData.point.id && !neighbors.pending) {
    let k = 0;
    for (const nb of neighbors.list) {
      if (k === GRID_N) break;
      const s = spriteFor(nb.id);
      if (s?.visible) items[SLOTS[k++]] = { s, score: nb.score };
    }
  } else {
    for (const i of SLOTS) items[i] = "pending";
  }
  items.forEach((it, i) => fillCell(gridCells[i], it, i === 4));
}

function gridCell() {
  const c = { root: el("div", { class: "cell blank" }), key: null, s: null, p: null, video: null };
  c.root.addEventListener("click", (e) => {
    if (e.detail > 1 || !c.s) return;
    if (e.metaKey || e.ctrlKey) { togglePick(c.p); return; }
    gridClicked = c.p;
    if (c.s !== selected) select(c.s);
  });
  c.root.addEventListener("dblclick", async (e) => {
    if (e.metaKey || e.ctrlKey) return;
    const p = gridClicked;
    if (!p || isFramePoint(p)) return;
    await addClipToTimeline(p.id);
    toast(`Added “${p.name}” to the timeline`);
  });
  c.root.addEventListener("pointerenter", () => startCellVideo(c));
  c.root.addEventListener("pointerleave", () => stopCellVideo(c));
  return c;
}

// Rebuilt only when the cell's clip (or its range, after a split) changes, so
// a hover video keeps playing through review and filter refreshes.
function fillCell(c, it, center) {
  const p = it && it !== "pending" ? it.s.userData.point : null;
  const key = p ? `${p.id}:${thumbUrl(p)}` : String(it);
  c.s = p ? it.s : null;
  c.p = p;
  if (c.key !== key) {
    c.key = key;
    stopCellVideo(c);
    c.root.replaceChildren();
    if (p) {
      c.root.append(
        el("img", { src: thumbUrl(p), alt: "", draggable: false }),
        el("div", { class: "cap" }, el("span", { class: "nm" }), el("span", { class: "score mono" })),
        el("button", {
          class: "fav", type: "button", hidden: isFramePoint(p),
          onclick: (e) => { e.stopPropagation(); e.currentTarget.blur(); if (c.s) run(() => toggleFavorite(c.s)); },
          ondblclick: (e) => e.stopPropagation(),
        }),
      );
      if (c.root.matches(":hover")) startCellVideo(c);
    } else if (it === "pending") {
      c.root.append(el("div", { class: "hint" }, "…"));
    }
  }
  c.root.className = `cell${center ? " center" : ""}${p ? "" : " blank"}${p?.review ? ` ${p.review}` : ""}`
    + (p && picked.has(p.id) ? " picked" : "");
  if (!p) { c.root.removeAttribute("title"); return; }
  const dur = isFramePoint(p) ? fmtTime(p.t) : `${p.duration.toFixed(1)} s`;
  setHeart(c.root.querySelector(".fav"), !!p.favorite);
  c.root.querySelector(".nm").textContent = p.name;
  c.root.querySelector(".score").textContent = center ? dur : `${dur} · ${it.score.toFixed(2)}`;
  c.root.title = center ? `${p.name} · selected` : `${p.name} · cosine ${it.score.toFixed(3)} · click to center it`;
}

// A muted preview of the clip's in→out range while the pointer is over its
// cell, looped from the render loop like the side panel's player.
function startCellVideo(c) {
  const p = c.p;
  if (!p || p.kind === "image" || c.video) return;
  const [a, b] = rangeOf(p);
  const v = el("video", { src: `/api/sources/${p.source_id}/media#t=${a},${b}`, muted: true, autoplay: true, playsinline: true });
  v.muted = true;
  c.video = v;
  c.root.insertBefore(v, c.root.querySelector(".cap"));
}

function stopCellVideo(c) {
  if (!c.video) return;
  c.video.pause();
  c.video.removeAttribute("src");
  c.video.load();
  c.video.remove();
  c.video = null;
}

function stopGridVideos() {
  for (const c of gridCells ?? []) stopCellVideo(c);
}

function loopGridVideos() {
  for (const c of gridCells ?? []) {
    const v = c.video, p = c.p;
    if (!v || !p) continue;
    const [a, b] = rangeOf(p);
    if (v.currentTime >= b - 0.5 / (p.fps || 30) || v.currentTime < a - 0.5) {
      v.currentTime = a;
      if (v.paused) v.play().catch(() => {});
    }
  }
}

function showSelected(p) {
  const panel = $("map-selected");
  panel.classList.remove("empty");
  panel.querySelector("video")?.pause();
  framePane.stop();
  if (isFramePoint(p)) {
    cur = null;
    framePane.show(panel, p, frameCtx);
    renderReviewState(p);
    renderLabels(p);
    framePane.prefetch(peekForward()?.userData.point);
    return;
  }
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
    el("div", { class: "name" },
      el("button", {
        class: "fav", type: "button",
        onclick: (e) => {
          e.currentTarget.blur();
          const s = spriteFor(p.id);
          if (s) run(() => toggleFavorite(s));
        },
      }),
      el("span", {}, p.name)),
    el("div", { class: "review-state" }),
    el("div", { class: "hint mono" }, p.kind === "image" ? `still · ${p.duration.toFixed(1)} s`
      : `${fmtTime(p.in_t)} → ${fmtTime(p.out_t)} · ${p.duration.toFixed(2)} s`),
    el("div", { class: "row", style: { marginTop: "8px" } },
      el("button", {
        class: "primary",
        onclick: async (e) => {
          e.currentTarget.blur();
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
        onclick: (e) => { e.currentTarget.blur(); run(splitSelected); },
      }, "Split at playhead")])),
    tagEditor({
      tags: p.tags ?? [],
      onSave: async (tags) => {
        const out = await api.put(`/api/clips/${p.id}/tags`, { tags });
        p.tags = out.tags;
        return out.tags;
      },
    }),
  );
  renderReviewState(p);
  renderFavorite(p);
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
  const slot = $("map-labels");
  const seq = ++labelSeq;
  if (!labelOpts.on) { slot.replaceChildren(); return; }
  if (!quiet) slot.replaceChildren(el("div", { class: "hint" }, "Finding nearest text…"));
  let data;
  try {
    data = await api.get(`${apiBase(p)}/${p.id}/labels?n=${labelOpts.n}`);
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
    slot.replaceChildren(el("div", { class: "hint" }, "Not embedded yet. Waiting for it…"));
    // The server has started the embed job; check again until it lands, unless
    // the selection, the options or the view changed in the meantime.
    setTimeout(() => {
      if (seq === labelSeq && state.view === "map") renderLabels(p, true);
    }, 2000);
    return;
  }
  // Image-text cosines crowd into a band ~0.05 wide, so bars measured from 0
  // would all look full; measure them over that band below the top score.
  const top = data.labels[0]?.score ?? 0;
  const base = top - 0.05;
  const barPct = (s) => Math.max(4, Math.min(100, ((s - base) / (top - base)) * 100));
  slot.replaceChildren(
    el("ol", { class: "labels" }, ...data.labels.map((l) => el("li", {},
      el("span", {}, l.text),
      el("span", { class: "score mono" }, l.score.toFixed(2)),
      el("div", { class: "bar" }, el("div", { style: { width: `${barPct(l.score)}%` } }))))),
    el("div", { class: "hint", style: { marginTop: "6px" } },
      "The closest of ~850 stock phrases by CLIP cosine. There is always a closest one, so compare the scores rather than trusting the top match."),
  );
}

// ---------- frames: what the frame pane needs from the map ----------

const frameCtx = {
  run,
  // A clip was cut around frame `p`: mark the frames it covers, keep `p`, and
  // with `advance` go on to where → would go.
  async created(p, clip, advance) {
    for (const s of sprites) {
      const q = s.userData.point;
      if (q.source_id === clip.source_id && q.t >= clip.in_t && q.t <= clip.out_t) q.covered = true;
    }
    const s = spriteFor(p.id);
    if (s && s.userData.point.review !== "kept") await setReview(s, "kept");
    else refresh();
    renderCount();
    emit("clips");
    if (advance && s === selected) await goForward();
  },
};
