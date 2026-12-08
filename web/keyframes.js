// Key frames in the Clipper: motion peaks previewed live on the motion graph
// while their settings change, extracted into the map's Frames mode, plus the
// opt-in object detection (YOLO + ByteTrack, server/detect.py).
//
// Peaks come from the server (server/peaks.py): the motion series convolved
// with a moving-regression slope kernel, peaks where that slope crosses zero
// going down. The slope is drawn faintly on the graph around its own zero line
// so the crossings can be seen.
//
// The settings are shared with the map's "Find frames in all videos" job
// (`settings()` / `saveSettings()`), so tuning one video tunes the batch.

import { api, $, el, toast, cssVar } from "./api.js";

const KEY = "splicebox.keyframes";
export const DEFAULTS = {
  window: 1.0, prominence: 0.4, gap: 2.0, max_len: 8.0,
  fps: 10, conf: 0.35, min_track: 0.3, classes: "",
};

export function settings() {
  let s = { ...DEFAULTS };
  try { s = { ...s, ...JSON.parse(localStorage.getItem(KEY) || "{}") }; } catch {}
  return s;
}

export function saveSettings(s) {
  try { localStorage.setItem(KEY, JSON.stringify(s)); } catch {}
}

export function classList(text) {
  return String(text || "").split(",").map((c) => c.trim()).filter(Boolean);
}

// The motion-peak part of the settings, as the server's PeaksIn wants it.
export function peakParams(s, stride) {
  return { stride, window: s.window, prominence: s.prominence, gap: s.gap, max_len: s.max_len };
}

// The object part, as ObjectsIn wants it (an empty class list means the defaults).
export function objectParams(s, defaults) {
  const classes = classList(s.classes);
  return { fps: s.fps, conf: s.conf, min_track: s.min_track, classes: classes.length ? classes : defaults };
}

const MOTION_INPUTS = { window: "kf-window", prominence: "kf-prom", gap: "kf-gap", max_len: "kf-maxlen" };
const OBJECT_INPUTS = { fps: "kf-fps", conf: "kf-conf", min_track: "kf-mintrack" };

let ctx = null;          // { src: () => source | null, stride: () => int, redraw: () => void }
let preview = null;      // { key, peaks, slope, step } for the open source and settings
let existing = [];       // this source's stored key frames
let objects = null;      // the server's object status for this source
let detectInfo = null;   // /api/detect/available
let previewTimer = null;
let objectTimer = null;
let seq = 0;

export function init(c) {
  ctx = c;
  const s = settings();
  for (const [k, id] of Object.entries({ ...MOTION_INPUTS, ...OBJECT_INPUTS })) {
    const input = $(id);
    input.value = String(s[k]);
    input.addEventListener("input", () => {
      const v = Number(input.value);
      if (!Number.isFinite(v) || v < 0) return;
      saveSettings({ ...settings(), [k]: v });
      if (k in MOTION_INPUTS) schedulePreview();
    });
    input.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === "Escape") input.blur(); });
  }
  const classes = $("kf-classes");
  classes.value = s.classes;
  classes.addEventListener("input", () => saveSettings({ ...settings(), classes: classes.value }));
  classes.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === "Escape") classes.blur(); });
  $("kf-extract").onclick = extract;
  $("kf-detect").onclick = detect;
  api.get("/api/detect/available").then((d) => {
    detectInfo = d;
    classes.placeholder = d.classes.join(", ");
    render();
  });
}

// The open source (or its motion) changed: forget everything and refetch.
export function reset() {
  seq++;
  clearTimeout(previewTimer);
  clearTimeout(objectTimer);
  preview = null;
  existing = [];
  objects = null;
  render();
  const src = ctx.src();
  if (!src || src.kind !== "video") return;
  loadExisting();
  loadObjects();
}

// Motion for the current stride is ready (or not): refresh the peak preview.
export function motionReady(ready) {
  if (ready) schedulePreview(0);
  else { preview = null; render(); }
}

function schedulePreview(delay = 200) {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(loadPreview, delay);
}

async function loadPreview() {
  const src = ctx.src();
  if (!src) return;
  const mine = seq;
  const p = peakParams(settings(), ctx.stride());
  const q = new URLSearchParams(Object.entries(p).map(([k, v]) => [k, String(v)]));
  const data = await api.get(`/api/sources/${src.id}/peaks?${q}`);
  if (mine !== seq || ctx.src()?.id !== src.id) return;
  preview = data.state === "done" ? { ...data, stride: p.stride } : null;
  render();
}

async function loadExisting() {
  const src = ctx.src();
  const mine = seq;
  const rows = await api.get(`/api/sources/${src.id}/frames`);
  if (mine !== seq) return;
  existing = rows;
  render();
}

async function loadObjects() {
  const src = ctx.src();
  if (!src) return;
  const mine = seq;
  const st = await api.get(`/api/sources/${src.id}/objects`);
  if (mine !== seq) return;
  applyObjects(st);
}

function applyObjects(st) {
  objects = st;
  clearTimeout(objectTimer);
  if (st.state === "queued" || st.state === "running") {
    objectTimer = setTimeout(loadObjects, 1000);
  } else if (st.state === "done") {
    loadExisting();
  }
  render();
}

async function extract() {
  const src = ctx.src();
  if (!src || !preview) return;
  $("kf-extract").disabled = true;
  try {
    const out = await api.post(`/api/sources/${src.id}/frames/motion`, peakParams(settings(), ctx.stride()));
    const parts = [`${out.added} new`];
    if (out.flagged) parts.push(`${out.flagged} merged`);
    if (out.removed) parts.push(`${out.removed} replaced`);
    toast(`Key frames: ${parts.join(" · ")}. They appear in Filter clips → Frames once embedded.`);
  } finally {
    await loadExisting();
  }
}

async function detect() {
  const src = ctx.src();
  if (!src || !detectInfo?.available) return;
  const p = objectParams(settings(), detectInfo.classes);
  applyObjects(await api.post(`/api/sources/${src.id}/objects`, p));
}

// ---------- rendering ----------

export function render() {
  const src = ctx?.src();
  const on = !!src && src.kind === "video" && src.playable;
  $("kf-row").hidden = !on || !preview;
  $("kf-objects-row").hidden = !on;
  renderStrip(on ? src : null);
  ctx?.redraw();
  if (!on) return;

  if (preview) {
    const n = preview.peaks.length;
    const stored = existing.filter((f) => f.motion_score != null).length;
    $("kf-readout").textContent = `${n} peak${n === 1 ? "" : "s"}${stored ? ` · ${stored} stored` : ""}`;
    $("kf-extract").textContent = `Extract ${n} frame${n === 1 ? "" : "s"}`;
    $("kf-extract").disabled = !n;
  }

  const btn = $("kf-detect");
  const status = $("kf-obj-status");
  if (!detectInfo) { btn.disabled = true; status.textContent = ""; return; }
  if (!detectInfo.available) {
    btn.disabled = true;
    status.textContent = detectInfo.hint;
    return;
  }
  const st = objects?.state;
  btn.disabled = st === "queued" || st === "running";
  btn.textContent = st === "done" ? "Detect again" : "Detect objects";
  if (st === "queued") status.textContent = "Queued…";
  else if (st === "running") {
    const pct = objects.total ? Math.round((100 * objects.done) / objects.total) : 0;
    status.textContent = `${objects.phase || "Starting"}… ${pct}%`;
  } else if (st === "error") status.textContent = `Failed: ${objects.error}`;
  else if (st === "done") {
    const born = existing.filter((f) => f.objects.length).length;
    status.textContent = `${objects.tracks} track${objects.tracks === 1 ? "" : "s"} · ${born} new-object frame${born === 1 ? "" : "s"} · ${objects.params.backend} @ ${objects.params.fps} fps`;
  } else status.textContent = `${detectInfo.model}, only when you press the button`;
}

// Ticks on the filmstrip: previewed peaks (blue), new-object frames (green).
function renderStrip(src) {
  const box = $("filmstrip-peaks");
  if (!src) { box.replaceChildren(); return; }
  const at = (t) => `${(t / src.duration) * 100}%`;
  const ticks = (preview?.peaks ?? []).map((p) => el("div", { class: "pk", style: { left: at(p.t) } }));
  for (const f of existing) {
    if (f.objects.length) ticks.push(el("div", { class: "ob", style: { left: at(f.t) }, title: f.objects.join(", ") }));
  }
  box.replaceChildren(...ticks);
}

// Called from the Clipper's drawGraph with its canvas context and time → x map.
export function drawOnGraph(g, x, W, H, dpr) {
  if (!preview) return;
  const { slope } = preview;
  if (slope.length) {
    // The slope on its own scale, zero at mid-height; 95th percentile of |slope|
    // fills it, so a few cut spikes don't flatten the rest.
    const mags = slope.map(Math.abs).sort((a, b) => a - b);
    const top = mags[Math.floor(0.95 * (mags.length - 1))] || 1;
    const mid = H / 2;
    const y = (v) => mid - Math.max(-1, Math.min(1, v / top)) * (mid - 2 * dpr);
    g.strokeStyle = "#ffffff22";
    g.lineWidth = dpr;
    g.beginPath();
    g.moveTo(0, mid);
    g.lineTo(W, mid);
    g.stroke();
    g.strokeStyle = "#ffffff55";
    g.beginPath();
    const step = preview.step;
    for (let i = 0; i < slope.length; i++) {
      const px = x(i * step), py = y(slope[i]);
      if (i) g.lineTo(px, py); else g.moveTo(px, py);
    }
    g.stroke();
  }
  g.strokeStyle = cssVar("--accent-2") || "#3aa0f0";
  g.lineWidth = 2 * dpr;
  for (const p of preview.peaks) {
    const px = x(p.t);
    g.beginPath();
    g.moveTo(px, 0);
    g.lineTo(px, H);
    g.stroke();
  }
  g.fillStyle = cssVar("--in") || "#4cc38a";
  for (const f of existing) {
    if (!f.objects.length) continue;
    g.fillRect(x(f.t) - dpr, H * 0.7, 2 * dpr, H * 0.3);
  }
}
