// The map's side panel for a key frame (Filter clips → Frames): look at the
// moment, choose in / out among the frames around it, cut a clip.
//
//   video        loops in→out; YOLO boxes drawn over it when the source has tracks
//   strip        TILES frames spanning t ± the window, with the in→out range lit,
//                other key frames as ticks, existing clips as bars, the playhead
//   motion       the source's motion curve under the strip, when analyzed
//
// Pointer on the strip moves the nearer of in / out there (and seeks to it).
// Keys (routed here by map3d.js while a frame is selected):
//   i / o     in / out at the playhead        space   play / pause the range
//   , / .     one frame (⇧ one second)        - / =   wider / narrower window
//   Enter     cut the clip, keep the frame and go on (like →)
//   ⇧Enter    cut the clip and stay           Esc     back to the suggested range
//
// The suggested range is the frame's hint (valley to valley of the motion
// peak, or the new object's track), widened to a frame either side of t at
// least. The window grows to fit it.

import { api, el, fmtTime, toast, fitCanvas, cssVar } from "./api.js";
import { state } from "./state.js";

const TILES = 15;
const WINDOWS = [2, 3, 5, 8, 12, 20, 30];  // seconds either side of the frame
const WIN_KEY = "splicebox.framePaneWindow";
const DEFAULT_HALF = 1.5;                  // range when a frame has no hint

let cur = null;  // the frame on show; see show()
const colors = {};
// CSS colours, read once: draw() runs on every animation frame.
const color = (name, fallback) => (colors[name] ??= cssVar(name) || fallback);
let seq = 0;
const motionCache = new Map(); // "source:stride" -> {times, values} | null
const stripCache = new Map();  // strip URL query -> Promise<meta>

function storedWindow() {
  let w = 5;
  try { w = Number(localStorage.getItem(WIN_KEY)) || 5; } catch {}
  return WINDOWS.includes(w) ? w : 5;
}

// In / out and the window for a frame before the user touches anything.
function initialRange(p) {
  const dur = p.source_duration;
  const frame = 1 / (p.fps || 30);
  let a = p.hint_in ?? p.t - DEFAULT_HALF;
  let b = p.hint_out ?? p.t + DEFAULT_HALF;
  a = Math.max(0, Math.min(a, p.t - frame));
  b = Math.min(dur, Math.max(b, p.t + frame));
  const need = Math.max(p.t - a, b - p.t) + 0.5;
  const win = WINDOWS.find((w) => w >= Math.max(need, storedWindow())) ?? WINDOWS[WINDOWS.length - 1];
  return { inT: a, outT: b, win };
}

function bounds(p, win) {
  return [Math.max(0, p.t - win), Math.min(p.source_duration, p.t + win)];
}

function stripMeta(p, win) {
  const [t0, t1] = bounds(p, win);
  const q = `t0=${t0.toFixed(3)}&t1=${t1.toFixed(3)}&n=${TILES}`;
  const key = `${p.source_id}?${q}`;
  if (!stripCache.has(key)) {
    const pr = api.get(`/api/sources/${p.source_id}/strip?${q}`);
    pr.catch(() => stripCache.delete(key));
    stripCache.set(key, pr);
    if (stripCache.size > 64) stripCache.delete(stripCache.keys().next().value);
  }
  return stripCache.get(key);
}

// Warm the strip for the frame → will go to next, so stepping feels instant.
export function prefetch(p) {
  if (!p || p.in_t !== undefined) return;
  stripMeta(p, initialRange(p).win).then((m) => { new Image().src = m.url; }).catch(() => {});
}

export function stop() {
  seq++;
  if (cur) cur.video.pause();
  cur = null;
}

export function show(panel, p, ctx) {
  stop();
  const mine = seq;
  const { inT, outT, win } = initialRange(p);
  const video = el("video", { src: `/api/sources/${p.source_id}/media#t=${inT}`, muted: true, playsinline: true });
  video.muted = true;
  const boxes = el("canvas", { class: "fp-boxes" });
  const play = el("button", { class: "map-play", title: "Play / pause the range (space)" }, "▶");
  const time = el("span", { class: "mono map-time" });
  const tiles = el("img", { class: "fp-tiles", alt: "", draggable: false });
  const over = el("canvas", { class: "fp-over", title: "Drag to move the nearer of in / out" });
  const motionCv = el("canvas", { class: "fp-motion" });
  const range = el("div", { class: "hint mono fp-range" });
  const flags = el("div", { class: "hint fp-flags" });

  cur = {
    p, ctx, video, boxes, over, motionCv, tiles, time, range, flags, play,
    inT, outT, win, t0: 0, t1: 0,
    clips: [], frames: [], motion: null, tracks: null, lastT: -1,
  };
  [cur.t0, cur.t1] = bounds(p, win);

  play.onclick = () => { play.blur(); togglePlay(); };
  video.addEventListener("play", () => (play.textContent = "❚❚"));
  video.addEventListener("pause", () => (play.textContent = "▶"));
  video.addEventListener("click", togglePlay);
  video.addEventListener("loadedmetadata", () => {
    if (cur?.video !== video) return;
    video.currentTime = cur.inT;
    video.play().catch(() => {});
  }, { once: true });

  for (const c of [over, motionCv]) attachDrag(c);

  panel.replaceChildren(
    el("div", { class: "fp-stage" }, video, boxes),
    el("div", { class: "transport map-transport" }, play, time),
    el("div", { class: "fp-strip" }, tiles, over),
    motionCv,
    range,
    el("div", { class: "name" }, el("span", {}, p.name)),
    el("div", { class: "review-state" }),
    flags,
    el("div", { class: "row", style: { marginTop: "8px" } },
      el("button", {
        class: "primary", title: "Cut in→out as a clip, keep this frame and go on (Enter)",
        onclick: (e) => { e.currentTarget.blur(); ctx.run(() => create(true)); },
      }, "Cut clip ⏎"),
      el("button", {
        title: "Cut in→out as a clip and stay here (⇧Enter)",
        onclick: (e) => { e.currentTarget.blur(); ctx.run(() => create(false)); },
      }, "Cut & stay"),
      el("button", {
        onclick: () => {
          state.sourceId = p.source_id;
          document.querySelector('#tabs button[data-view="clipper"]').click();
        },
      }, "Open source")),
  );
  renderText();
  loadWindow(mine);
  api.get(`/api/clips?source_id=${p.source_id}`).then((c) => { if (mine === seq) { cur.clips = c; renderText(); draw(); } });
  api.get(`/api/sources/${p.source_id}/frames`).then((f) => { if (mine === seq) { cur.frames = f; draw(); } });
  loadMotion(p).then((m) => { if (mine === seq) { cur.motion = m; draw(); } });
}

// Strip and tracks for the current window.
function loadWindow(mine) {
  const c = cur;
  c.tiles.removeAttribute("src");
  stripMeta(c.p, c.win).then((m) => {
    if (mine !== seq) return;
    c.tiles.src = m.url;
  }).catch((err) => { if (mine === seq) toast(`Strip failed: ${err.message}`, true); });
  api.get(`/api/sources/${c.p.source_id}/tracks?t0=${c.t0}&t1=${c.t1}`).then((tr) => {
    if (mine !== seq) return;
    c.tracks = tr.available ? tr : null;
    c.lastT = -1;
  });
  draw();
}

// The motion series at the Clipper's stride, if that has been analyzed.
async function loadMotion(p) {
  const strideInput = document.getElementById("motion-stride");
  const stride = Math.min(30, Math.max(1, Math.round(Number(strideInput?.value)) || 5));
  const key = `${p.source_id}:${stride}`;
  if (!motionCache.has(key)) {
    const st = await api.get(`/api/sources/${p.source_id}/motion?stride=${stride}`).catch(() => null);
    motionCache.set(key, st?.state === "done" ? { times: st.times, values: st.values } : null);
  }
  return motionCache.get(key);
}

// ---------- editing ----------

function frameLen() {
  return 1 / (cur.p.fps || 30);
}

function timeAt(canvas, e) {
  const r = canvas.getBoundingClientRect();
  const f = Math.min(Math.max((e.clientX - r.left) / (r.width || 1), 0), 1);
  return cur.t0 + f * (cur.t1 - cur.t0);
}

function setIn(t) {
  cur.inT = Math.max(0, Math.min(t, cur.outT - frameLen()));
  renderText();
  draw();
}

function setOut(t) {
  cur.outT = Math.min(cur.p.source_duration, Math.max(t, cur.inT + frameLen()));
  renderText();
  draw();
}

function attachDrag(canvas) {
  let handle = null;
  const apply = (e) => {
    const t = timeAt(canvas, e);
    if (handle === "in") setIn(t); else setOut(t);
    cur.video.currentTime = handle === "in" ? cur.inT : cur.outT;
  };
  canvas.addEventListener("pointerdown", (e) => {
    if (!cur || e.button !== 0) return;
    const t = timeAt(canvas, e);
    handle = Math.abs(t - cur.inT) <= Math.abs(t - cur.outT) ? "in" : "out";
    canvas.setPointerCapture(e.pointerId);
    cur.video.pause();
    apply(e);
  });
  canvas.addEventListener("pointermove", (e) => { if (handle && cur) apply(e); });
  const end = () => (handle = null);
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
}

function togglePlay() {
  if (!cur) return;
  const v = cur.video;
  if (v.paused) {
    if (v.currentTime < cur.inT || v.currentTime >= cur.outT - frameLen() / 2) v.currentTime = cur.inT;
    v.play().catch(() => {});
  } else v.pause();
}

function setWindow(dir) {
  const i = WINDOWS.indexOf(cur.win);
  const need = Math.max(cur.p.t - cur.inT, cur.outT - cur.p.t);
  const next = WINDOWS[i + dir];
  if (next == null || next < need) return;
  cur.win = next;
  try { localStorage.setItem(WIN_KEY, String(next)); } catch {}
  [cur.t0, cur.t1] = bounds(cur.p, next);
  renderText();
  loadWindow(seq);
}

async function create(advance) {
  if (!cur) return;
  const { p, ctx } = cur;
  const inT = Math.max(0, cur.inT);
  const outT = Math.min(p.source_duration, cur.outT);
  if (!(outT - inT >= frameLen() - 1e-6)) { toast("Set in before out"); return; }
  const clip = await api.post("/api/clips", { source_id: p.source_id, in_t: inT, out_t: outT, name: p.name });
  toast(`Cut ${fmtTime(inT)}–${fmtTime(outT)} · ${(outT - inT).toFixed(2)} s`);
  if (cur?.p === p) {
    cur.clips.push(clip);
    renderText();
    draw();
  }
  await ctx.created(p, clip, advance);
}

export function onKey(e) {
  if (!cur) return false;
  const v = cur.video;
  if (e.key === " ") togglePlay();
  else if (e.code === "Comma" || e.code === "Period") {
    v.pause();
    const d = (e.code === "Comma" ? -1 : 1) * (e.shiftKey ? 1 : frameLen());
    v.currentTime = Math.min(Math.max(v.currentTime + d, cur.t0), cur.t1);
  } else if (e.key === "i" || e.key === "I") setIn(v.currentTime);
  else if (e.key === "o" || e.key === "O") setOut(v.currentTime);
  else if (e.key === "Enter") cur.ctx.run(() => create(!e.shiftKey));
  else if (e.key === "-" || e.key === "_") setWindow(1);
  else if (e.key === "=" || e.key === "+") setWindow(-1);
  else if (e.key === "Escape") {
    const r = initialRange(cur.p);
    cur.inT = r.inT;
    cur.outT = r.outT;
    renderText();
    draw();
  } else return false;
  e.preventDefault();
  return true;
}

// ---------- drawing ----------

// Every animation frame while the map shows: loop the range, follow the playhead.
export function tick() {
  if (!cur) return;
  const v = cur.video;
  if (!v.paused && (v.currentTime >= cur.outT - frameLen() / 2 || v.currentTime < cur.inT - 0.5)) {
    v.currentTime = cur.inT;
  }
  if (v.currentTime !== cur.lastT) {
    cur.lastT = v.currentTime;
    cur.time.textContent = `${fmtTime(v.currentTime)}`;
    draw();
  }
}

function renderText() {
  const { p, inT, outT, clips } = cur;
  cur.range.textContent = `in ${fmtTime(inT)} → out ${fmtTime(outT)} · ${(outT - inT).toFixed(2)} s · ±${cur.win} s`;
  const bits = [];
  if (p.motion_score != null) bits.push(`motion peak (${p.motion_score.toFixed(2)})`);
  if (p.objects?.length) bits.push(`new: ${p.objects.join(", ")}`);
  const inside = clips.filter((c) => c.in_t <= p.t && p.t <= c.out_t);
  if (inside.length) bits.push(`inside ${inside.map((c) => c.name).join(", ")}`);
  cur.flags.textContent = bits.join(" · ");
}

function draw() {
  if (!cur) return;
  drawOver();
  drawMotion();
  drawBoxes();
}

function xOf(t, W) {
  return ((t - cur.t0) / ((cur.t1 - cur.t0) || 1)) * W;
}

function drawOver() {
  const c = cur.over;
  const [W, H, dpr] = fitCanvas(c);
  const g = c.getContext("2d");
  g.clearRect(0, 0, W, H);
  const a = xOf(cur.inT, W), b = xOf(cur.outT, W);
  g.fillStyle = "#000000a0";
  g.fillRect(0, 0, Math.max(0, a), H);
  g.fillRect(b, 0, Math.max(0, W - b), H);
  const green = color("--in", "#4cc38a");
  g.fillStyle = green;
  g.fillRect(a - dpr, 0, 2 * dpr, H);
  g.fillRect(b - dpr, 0, 2 * dpr, H);
  g.fillStyle = color("--accent", "#f0a63a");
  for (const cl of cur.clips) {
    const x0 = xOf(cl.in_t, W), x1 = xOf(cl.out_t, W);
    if (x1 < 0 || x0 > W) continue;
    g.fillRect(x0, H - 5 * dpr, Math.max(dpr, x1 - x0), 5 * dpr);
  }
  for (const f of cur.frames) {
    const x = xOf(f.t, W);
    if (x < 0 || x > W) continue;
    const me = f.id === cur.p.id;
    g.fillStyle = me ? color("--accent", "#f0a63a") : "#ffffffb0";
    g.fillRect(x - (me ? 1.5 : 1) * dpr, 0, (me ? 3 : 2) * dpr, (me ? 12 : 7) * dpr);
  }
  g.fillStyle = "#fff";
  g.fillRect(xOf(cur.video.currentTime, W) - dpr / 2, 0, dpr, H);
}

function drawMotion() {
  const c = cur.motionCv;
  c.hidden = !cur.motion;
  if (!cur.motion) return;
  const [W, H, dpr] = fitCanvas(c);
  const g = c.getContext("2d");
  g.clearRect(0, 0, W, H);
  const { times, values } = cur.motion;
  let top = 0;
  for (let i = 0; i < times.length; i++) if (times[i] >= cur.t0 && times[i] <= cur.t1) top = Math.max(top, values[i]);
  if (!(top > 0)) return;
  const a = xOf(cur.inT, W), b = xOf(cur.outT, W);
  g.fillStyle = "#4cc38a22";
  g.fillRect(a, 0, b - a, H);
  g.strokeStyle = color("--accent", "#f0a63a");
  g.lineWidth = dpr;
  g.beginPath();
  let started = false;
  for (let i = 0; i < times.length; i++) {
    if (times[i] < cur.t0 - 1 || times[i] > cur.t1 + 1) continue;
    const x = xOf(times[i], W), y = H - (values[i] / top) * (H - 2 * dpr) - dpr;
    if (started) g.lineTo(x, y); else { g.moveTo(x, y); started = true; }
  }
  g.stroke();
  g.fillStyle = "#fff";
  g.fillRect(xOf(cur.video.currentTime, W) - dpr / 2, 0, dpr, H);
}

// YOLO boxes of the detection sample nearest the playhead, over the picture
// (object-fit: contain, so inside the letterbox).
function drawBoxes() {
  const c = cur.boxes, v = cur.video;
  const tr = cur.tracks;
  c.style.width = `${v.clientWidth}px`;
  c.style.height = `${v.clientHeight}px`;
  const [W, H, dpr] = fitCanvas(c);
  const g = c.getContext("2d");
  g.clearRect(0, 0, W, H);
  if (!tr || !tr.samples.length || !v.videoWidth) return;
  const t = v.currentTime;
  let best = null;
  for (const s of tr.samples) if (!best || Math.abs(s[0] - t) < Math.abs(best[0] - t)) best = s;
  if (!best || Math.abs(best[0] - t) > 0.2) return;
  const k = Math.min(W / v.videoWidth, H / v.videoHeight);
  const pw = v.videoWidth * k, ph = v.videoHeight * k;
  const ox = (W - pw) / 2, oy = (H - ph) / 2;
  g.lineWidth = 2 * dpr;
  g.font = `${11 * dpr}px system-ui, sans-serif`;
  for (const [id, cls, conf, x0, y0, x1, y1] of best[1]) {
    const hue = (id * 67) % 360;
    g.strokeStyle = `hsl(${hue} 80% 60%)`;
    g.strokeRect(ox + x0 * pw, oy + y0 * ph, (x1 - x0) * pw, (y1 - y0) * ph);
    const label = `${tr.names[String(cls)] ?? cls} ${Math.round(conf * 100)}%`;
    g.fillStyle = `hsl(${hue} 80% 60%)`;
    const tw = g.measureText(label).width + 6 * dpr;
    // Above the box, or just inside it when the box touches the top.
    const top = oy + y0 * ph - 14 * dpr >= 0 ? oy + y0 * ph - 14 * dpr : oy + y0 * ph;
    g.fillRect(ox + x0 * pw, top, tw, 14 * dpr);
    g.fillStyle = "#000";
    g.fillText(label, ox + x0 * pw + 3 * dpr, top + 11 * dpr);
  }
}
