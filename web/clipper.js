// Clipper: scrub a source on a thumbnail filmstrip, mark in/out, extract clips.
//   i  in point at playhead     o  out point at playhead     e  extract clip
//   space  play/pause           ←/→ one frame                ⇧←/⇧→ one second

import { api, $, el, fmtTime, toast } from "./api.js";
import { state, on, emit, addClipToTimeline } from "./state.js";
import { tagEditor } from "./tags.js";
import { segments, histogram, otsu, percentile, quantile } from "./motion.js";

let src = null;        // the open source
let clips = [];
let inT = null;
let outT = null;
let raf = null;
let proxyTimer = null;
let stripTimer = null;
let lastStripKey = null;
let openSeq = 0;
// Motion analysis of the open source: the server's "done" payload, the chosen
// threshold and the value that tops the graph's scale.
let motion = null;
let motionTimer = null;
let motionJob = null;   // the server's job state while one is queued or running
let motionExtracting = false;
const video = () => $("clip-video");

export function init() {
  const v = video();
  $("clip-play").onclick = togglePlay;
  v.addEventListener("play", () => ($("clip-play").textContent = "❚❚"));
  v.addEventListener("pause", () => ($("clip-play").textContent = "▶"));
  v.addEventListener("click", togglePlay);

  const strip = $("filmstrip");
  let scrubbing = false;
  const seekFromEvent = (e) => {
    if (!src || src.kind !== "video" || !src.playable) return;
    const r = strip.getBoundingClientRect();
    if (!r.width) return;
    const f = Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1);
    v.currentTime = f * src.duration;
  };
  strip.addEventListener("pointerdown", (e) => {
    if (!src || src.kind !== "video" || !src.playable) return;
    scrubbing = true;
    strip.setPointerCapture(e.pointerId);
    v.pause();
    seekFromEvent(e);
  });
  strip.addEventListener("pointermove", (e) => scrubbing && seekFromEvent(e));
  strip.addEventListener("pointerup", () => (scrubbing = false));
  strip.addEventListener("pointercancel", () => (scrubbing = false));

  new ResizeObserver(() => {
    if (state.view !== "clipper" || !src || strip.clientWidth <= 0) return;
    clearTimeout(stripTimer);
    stripTimer = setTimeout(() => {
      if (state.view === "clipper" && src) loadFilmstrip();
    }, 150);
  }).observe(strip);
  on("clips", () => state.view === "clipper" && src && loadClips());
  initMotion();
}

export async function show() {
  if (state.sourceId == null) {
    showEmpty("Open a source from the Library.");
    return;
  }
  if (!src || src.id !== state.sourceId) await open(state.sourceId);
  else loadMotion();
  if (state.view === "clipper") tick();
}

export function hide() {
  openSeq++;
  cancelAnimationFrame(raf);
  clearTimeout(proxyTimer);
  clearTimeout(stripTimer);
  clearTimeout(motionTimer);
  video().pause();
}

function showEmpty(msg) {
  src = null;
  lastStripKey = null;
  $("clip-empty").textContent = msg;
  $("clip-empty").hidden = false;
  const v = video();
  v.pause();
  v.hidden = true;
  v.removeAttribute("src");
  v.load();
  $("clip-image").hidden = true;
  $("clip-list").replaceChildren();
  $("clipper-title").textContent = "Clips";
  $("filmstrip-img").style.backgroundImage = "";
  resetMotion();
}

async function open(id) {
  const seq = ++openSeq;
  clearTimeout(proxyTimer);
  const fetched = await api.get(`/api/sources/${id}`);
  if (seq !== openSeq || state.view !== "clipper") return;
  src = fetched;
  lastStripKey = null;
  inT = outT = null;
  $("clipper-title").textContent = src.name;
  const v = video();
  const img = $("clip-image");
  if (src.kind === "image") {
    v.pause();
    v.hidden = true;
    v.removeAttribute("src");
    v.load();
    if (!src.playable) {
      img.hidden = true;
      $("clip-empty").hidden = false;
      $("clip-empty").textContent = "This image couldn't be converted for display.";
    } else {
      img.hidden = false;
      img.src = `/api/sources/${id}/media`;
      $("clip-empty").hidden = true;
    }
  } else if (!src.playable) {
    v.pause();
    v.hidden = true;
    v.removeAttribute("src");
    v.load();
    img.hidden = true;
    $("clip-empty").hidden = false;
    $("clip-empty").textContent =
      src.proxy_state === "error" ? "This file couldn't be converted for playback."
                                  : "Preparing a browser-playable proxy…";
    if (src.proxy_state === "pending") {
      proxyTimer = setTimeout(() => { src = null; show(); }, 2000);
    }
  } else {
    img.hidden = true;
    v.hidden = false;
    $("clip-empty").hidden = true;
    v.src = `/api/sources/${id}/media`;
  }
  resetMotion();
  loadFilmstrip();
  loadClips();
  renderMarks();
  loadMotion();
}

async function loadFilmstrip() {
  if (!src) return;
  const strip = $("filmstrip");
  const width = strip.clientWidth;
  if (width <= 0) return;
  const id = src.id;
  const kind = src.kind;
  const tileW = Math.max(24, (90 * src.width) / src.height);
  const n = kind === "image" ? 1 : Math.max(8, Math.min(120, Math.round(width / tileW)));
  const key = `${id}:${n}`;
  if (key === lastStripKey) return;
  lastStripKey = key;
  const meta = await api.get(`/api/sources/${id}/filmstrip?n=${n}`);
  if (!src || src.id !== id) return;
  $("filmstrip-img").style.backgroundImage = `url(${meta.url})`;
  // A single still is shown at its own aspect, repeated across the strip.
  $("filmstrip-img").style.backgroundSize = kind === "image" ? "auto 100%" : "100% 100%";
  $("filmstrip-img").style.backgroundRepeat = kind === "image" ? "repeat-x" : "no-repeat";
}

async function loadClips() {
  clips = await api.get(`/api/clips?source_id=${src.id}`);
  $("clip-list").replaceChildren(...(clips.length ? clips.map(clipRow)
    : [el("li", { class: "empty", style: { display: "block" } }, "Mark in (i) and out (o), then press e.")]));
  const segs = $("filmstrip-clips");
  segs.replaceChildren();
  if (src.kind === "video") {
    for (const c of clips) {
      segs.append(el("div", {
        class: "seg", title: c.name,
        style: { left: `${(c.in_t / src.duration) * 100}%`, width: `${((c.out_t - c.in_t) / src.duration) * 100}%` },
      }));
    }
  }
}

function clipRow(c) {
  const name = el("div", { class: "name", title: "Double-click to rename" }, c.name);
  name.addEventListener("click", (e) => {
    if (name.isContentEditable) e.stopPropagation();
  });
  name.addEventListener("dblclick", (e) => {
    e.stopPropagation();
    name.contentEditable = "true";
    name.focus();
    document.getSelection().selectAllChildren(name);
  });
  name.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); name.blur(); }
    if (e.key === "Escape") { name.textContent = c.name; name.blur(); }
  });
  name.addEventListener("blur", async () => {
    name.contentEditable = "false";
    const v = name.textContent.trim();
    if (!v) {
      name.textContent = c.name;
    } else if (v !== c.name) {
      await api.patch(`/api/clips/${c.id}`, { name: v });
      emit("clips");
    }
  });
  return el("li", {
    onclick: (e) => {
      if (!src || src.kind !== "video" || !src.playable) return;
      if (e.target === name && e.detail >= 2) return;
      inT = c.in_t;
      outT = c.out_t;
      video().currentTime = c.in_t;
      renderMarks();
    },
  },
    el("img", { src: `${c.thumb_url}?v=${c.in_t}-${c.out_t}`, loading: "lazy" }),
    el("div", {}, name,
      el("div", { class: "sub mono" },
        src.kind === "video" ? `${fmtTime(c.in_t)} → ${fmtTime(c.out_t)}` : `${c.duration.toFixed(1)} s still`),
      clipTagEditor(c)),
    el("div", { class: "actions" },
      el("button", {
        title: "Add to the active timeline",
        onclick: async (e) => {
          e.stopPropagation();
          await addClipToTimeline(c.id);
          toast(`Added “${c.name}” to the timeline`);
        },
      }, "+TL"),
      el("button", {
        title: "Delete clip",
        onclick: async (e) => {
          e.stopPropagation();
          await api.del(`/api/clips/${c.id}`);
          emit("clips");
          emit("timeline", null);
        },
      }, "✕")),
  );
}

function clipTagEditor(c) {
  return tagEditor({
    tags: c.tags ?? [],
    onSave: async (tags) => {
      const out = await api.put(`/api/clips/${c.id}/tags`, { tags });
      c.tags = out.tags;
      return out.tags;
    },
  });
}

function renderMarks() {
  $("clip-in").textContent = inT == null ? "—" : fmtTime(inT);
  $("clip-out").textContent = outT == null ? "—" : fmtTime(outT);
  const range = $("filmstrip-range");
  if (!src || src.kind !== "video" || (inT == null && outT == null)) {
    range.style.display = "none";
    return;
  }
  const a = inT ?? 0;
  const b = outT ?? src.duration;
  range.style.display = "block";
  range.style.left = `${(a / src.duration) * 100}%`;
  range.style.width = `${(Math.max(0, b - a) / src.duration) * 100}%`;
}

function tick() {
  cancelAnimationFrame(raf);
  const step = () => {
    if (src && src.kind === "video" && src.playable) {
      const t = video().currentTime;
      $("filmstrip-head").style.left = `${(t / src.duration) * 100}%`;
      $("motion-head").style.left = `${(t / src.duration) * 100}%`;
      $("clip-time").textContent = `${fmtTime(t)} / ${fmtTime(src.duration)}`;
    } else {
      $("filmstrip-head").style.left = "-10px";
      $("clip-time").textContent = src ? (src.kind === "image" ? "still image" : "proxy pending") : "";
    }
    raf = requestAnimationFrame(step);
  };
  step();
}

function togglePlay() {
  const v = video();
  if (!src || src.kind !== "video" || !src.playable) return;
  if (v.paused) v.play().catch(() => {}); else v.pause();
}

async function extract() {
  if (!src || src.kind !== "video" || !src.playable) return;
  const a = Math.min(Math.max(0, inT ?? 0), src.duration);
  const b = Math.min(Math.max(0, outT ?? src.duration), src.duration);
  if (b - a < 1 / src.fps) {
    toast("The out point must come after the in point", true);
    return;
  }
  const clip = await api.post("/api/clips", { source_id: src.id, in_t: a, out_t: b });
  toast(`Extracted “${clip.name}” (${clip.duration.toFixed(2)} s)`);
  inT = outT = null;
  renderMarks();
  emit("clips");
}

export function onKey(e) {
  if (!src || src.kind !== "video" || !src.playable) return;
  const v = video();
  const frame = 1 / (src.fps || 30);
  switch (e.key) {
    case "i":
      inT = Math.min(Math.max(0, v.currentTime), src.duration);
      if (outT != null && outT <= inT) outT = null;
      renderMarks();
      break;
    case "o":
      outT = Math.min(Math.max(0, v.currentTime), src.duration);
      if (inT != null && inT >= outT) inT = null;
      renderMarks();
      break;
    case "e":
      extract();
      break;
    case " ":
      togglePlay();
      break;
    case "ArrowLeft":
      v.pause();
      v.currentTime = Math.max(0, v.currentTime - (e.shiftKey ? 1 : frame));
      break;
    case "ArrowRight":
      v.pause();
      v.currentTime = Math.min(src.duration, v.currentTime + (e.shiftKey ? 1 : frame));
      break;
    case "Escape":
      inT = outT = null;
      renderMarks();
      break;
    default:
      return;
  }
  e.preventDefault();
}

// ---------- motion ----------

const motionOn = () => src && src.kind === "video" && src.playable;

function strideValue() {
  const n = Math.round(Number($("motion-stride").value));
  return Number.isFinite(n) ? Math.min(30, Math.max(1, n)) : 5;
}

function numberValue(id, fallback) {
  const v = Number($(id).value);
  return Number.isFinite(v) && v >= 0 ? v : fallback;
}

function initMotion() {
  $("motion-stride").addEventListener("change", () => {
    $("motion-stride").value = strideValue();
    clearTimeout(motionTimer);
    motion = motionJob = null;
    $("motion-status").textContent = "";
    renderMotion();
    loadMotion();
  });
  $("motion-run").onclick = runMotion;
  $("motion-gap").addEventListener("input", () => renderMotion());
  $("motion-min").addEventListener("input", () => renderMotion());
  $("motion-extract").onclick = extractMotion;

  // Graph: drag the threshold line, or click/drag anywhere else to seek.
  const graph = $("motion-graph");
  let drag = null; // "seek" | "threshold"
  const thresholdY = () => {
    const h = graph.clientHeight;
    return h - Math.min(motion.threshold / motion.scaleMax, 1) * h;
  };
  const nearThreshold = (e) =>
    motion && Math.abs(e.clientY - graph.getBoundingClientRect().top - thresholdY()) <= 6;
  const apply = (e) => {
    const r = graph.getBoundingClientRect();
    if (drag === "threshold") {
      const f = 1 - (e.clientY - r.top) / r.height;
      setThreshold(Math.min(Math.max(f, 0), 1) * motion.scaleMax);
    } else if (motionOn() && r.width) {
      const f = Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1);
      video().currentTime = f * src.duration;
    }
  };
  graph.addEventListener("pointerdown", (e) => {
    if (!motion) return;
    drag = nearThreshold(e) ? "threshold" : "seek";
    if (drag === "seek") video().pause();
    graph.setPointerCapture(e.pointerId);
    apply(e);
  });
  graph.addEventListener("pointermove", (e) => {
    if (drag) apply(e);
    else graph.classList.toggle("on-threshold", !!nearThreshold(e));
  });
  const end = () => (drag = null);
  graph.addEventListener("pointerup", end);
  graph.addEventListener("pointercancel", end);

  // Histogram: the threshold follows the pointer along the value axis.
  const hist = $("motion-hist");
  let histDrag = false;
  const histApply = (e) => {
    const r = hist.getBoundingClientRect();
    const f = Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1);
    setThreshold(f * motion.scaleMax);
  };
  hist.addEventListener("pointerdown", (e) => {
    if (!motion) return;
    histDrag = true;
    hist.setPointerCapture(e.pointerId);
    histApply(e);
  });
  hist.addEventListener("pointermove", (e) => histDrag && histApply(e));
  hist.addEventListener("pointerup", () => (histDrag = false));
  hist.addEventListener("pointercancel", () => (histDrag = false));

  new ResizeObserver(() => state.view === "clipper" && motion && drawGraph())
    .observe($("motion-graph-wrap"));
}

function resetMotion() {
  clearTimeout(motionTimer);
  motion = motionJob = null;
  $("motion-status").textContent = "";
  renderMotion();
}

function setThreshold(v) {
  motion.threshold = v;
  renderMotion();
}

async function loadMotion() {
  if (!motionOn()) return;
  const id = src.id;
  const stride = strideValue();
  const seq = openSeq;
  const st = await api.get(`/api/sources/${id}/motion?stride=${stride}`);
  if (seq !== openSeq || !src || src.id !== id || stride !== strideValue()) return;
  applyMotion(st);
}

async function runMotion() {
  if (!motionOn()) return;
  const id = src.id;
  const stride = strideValue();
  const seq = openSeq;
  $("motion-run").disabled = true;
  let st;
  try {
    st = await api.post(`/api/sources/${id}/motion`, { stride });
  } catch (e) {
    renderMotion();
    throw e;
  }
  if (seq !== openSeq || !src || src.id !== id || stride !== strideValue()) return;
  applyMotion(st);
}

function applyMotion(st) {
  clearTimeout(motionTimer);
  const status = $("motion-status");
  motionJob = st.state === "queued" || st.state === "running" ? st.state : null;
  if (st.state === "done") {
    const values = st.values;
    const threshold = otsu(values);
    // Scale to ordinary motion, not to the few cut/flash spikes: those just
    // clip at the top of the graph and pile into the histogram's last bin.
    const top = Math.max(quantile(values, 0.95) * 1.5, threshold * 2);
    motion = { data: st, threshold, scaleMax: top || values.reduce((a, v) => Math.max(a, v), 0) || 1 };
    status.textContent = `${values.length} points`;
  } else {
    motion = null;
    if (st.state === "queued" || st.state === "running") {
      const pct = st.total ? Math.round((100 * st.done) / st.total) : 0;
      status.textContent = st.state === "queued" ? "Queued…" : `Analyzing… ${pct}%`;
      motionTimer = setTimeout(loadMotion, 500);
    } else if (st.state === "error") {
      status.textContent = `Failed: ${st.error}`;
    } else {
      status.textContent = "";
    }
  }
  renderMotion();
}

function currentSegments() {
  if (!motion || !src) return [];
  const { times, values, step } = motion.data;
  return segments(times, values, motion.threshold, {
    step,
    duration: src.duration,
    mergeGap: numberValue("motion-gap", 0.5),
    // The clipper refuses clips under a frame, so never offer one.
    minLen: Math.max(numberValue("motion-min", 0.5), 1 / (src.fps || 30)),
  });
}

function renderMotion() {
  const on = !!motionOn();
  $("motion-panel").hidden = !on;
  const segs = currentSegments();
  const overlay = $("filmstrip-motion");
  overlay.replaceChildren(...segs.map((s) => el("div", {
    class: "seg",
    style: { left: `${(s.in_t / src.duration) * 100}%`, width: `${((s.out_t - s.in_t) / src.duration) * 100}%` },
  })));
  if (!on) return;

  const stride = strideValue();
  $("motion-rate").textContent = `≈ ${(src.fps / stride).toFixed(stride === 1 ? 0 : 1)} pts/s`;
  $("motion-run").disabled = !!motion || !!motionJob;
  $("motion-run").textContent = motion ? "Analyzed" : "Analyze motion";
  $("motion-graph-wrap").hidden = !motion;
  $("motion-extract-row").hidden = !motion;
  if (!motion) return;

  const total = segs.reduce((a, s) => a + s.out_t - s.in_t, 0);
  const pct = Math.round(percentile(motion.data.values, motion.threshold));
  $("motion-readout").textContent =
    `threshold ${motion.threshold.toFixed(4)} · ${pct}th pct · ${segs.length} clip${segs.length === 1 ? "" : "s"} · ${total.toFixed(1)} s`;
  const btn = $("motion-extract");
  btn.textContent = motionExtracting ? "Extracting…" : `Extract ${segs.length} clip${segs.length === 1 ? "" : "s"}`;
  btn.disabled = motionExtracting || !segs.length;
  drawGraph(segs);
  drawHist();
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function fitCanvas(c) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(c.clientWidth * dpr));
  const h = Math.max(1, Math.round(c.clientHeight * dpr));
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  return [w, h, dpr];
}

function drawGraph(segs = currentSegments()) {
  if (!motion || !src) return;
  const c = $("motion-graph");
  const [W, H, dpr] = fitCanvas(c);
  const g = c.getContext("2d");
  g.clearRect(0, 0, W, H);
  const { times, values } = motion.data;
  const x = (t) => (t / src.duration) * W;
  const y = (v) => H - Math.min(v / motion.scaleMax, 1) * (H - 2 * dpr) - dpr;

  g.fillStyle = "#3aa0f033";
  for (const s of segs) g.fillRect(x(s.in_t), 0, Math.max(1, x(s.out_t) - x(s.in_t)), H);

  g.strokeStyle = cssVar("--accent") || "#f0a63a";
  g.lineWidth = dpr;
  g.beginPath();
  for (let i = 0; i < values.length; i++) {
    const px = x(times[i]);
    const py = y(values[i]);
    if (i) g.lineTo(px, py); else g.moveTo(px, py);
  }
  g.stroke();

  const ty = y(motion.threshold);
  g.strokeStyle = "#fff";
  g.setLineDash([4 * dpr, 3 * dpr]);
  g.beginPath();
  g.moveTo(0, ty);
  g.lineTo(W, ty);
  g.stroke();
  g.setLineDash([]);
}

function drawHist() {
  const c = $("motion-hist");
  const [W, H, dpr] = fitCanvas(c);
  const g = c.getContext("2d");
  g.clearRect(0, 0, W, H);
  const bins = 60;
  const counts = histogram(motion.data.values, bins, 0, motion.scaleMax);
  // Square-root heights, so the sparse "moving" tail stays visible next to a
  // tall pile of still samples.
  const top = Math.sqrt(Math.max(...counts, 1));
  const bw = W / bins;
  const thX = Math.min(motion.threshold / motion.scaleMax, 1) * W;
  for (let i = 0; i < bins; i++) {
    const h = (Math.sqrt(counts[i]) / top) * (H - 2 * dpr);
    g.fillStyle = (i + 0.5) * bw > thX ? (cssVar("--accent-2") || "#3aa0f0") : (cssVar("--muted") || "#8b929c");
    g.fillRect(i * bw + 0.5, H - h, Math.max(1, bw - 1), h);
  }
  g.strokeStyle = "#fff";
  g.lineWidth = 2 * dpr;
  g.beginPath();
  g.moveTo(thX, 0);
  g.lineTo(thX, H);
  g.stroke();
}

async function extractMotion() {
  if (!motionOn() || motionExtracting) return;
  const segs = currentSegments();
  if (!segs.length) return;
  const id = src.id;
  motionExtracting = true;
  renderMotion();
  let made = 0;
  try {
    for (const s of segs) {
      await api.post("/api/clips", { source_id: id, in_t: s.in_t, out_t: s.out_t });
      made++;
      toast(`Extracting… ${made}/${segs.length}`);
    }
    toast(`Extracted ${made} clip${made === 1 ? "" : "s"}`);
  } catch (e) {
    toast(`Stopped after ${made} of ${segs.length} clips: ${e.message}`, true);
  } finally {
    motionExtracting = false;
    emit("clips");
    renderMotion();
  }
}
