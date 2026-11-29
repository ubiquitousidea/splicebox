// Crop editor for one timeline item: a crop frame at the timeline's aspect
// ratio, keyframed over the item's duration.
//
// Moving or zooming the frame keys it at the playhead: it updates the key
// already there, or adds one. Between keys the frame is interpolated with
// crop.js, the same math the export uses on the server.
//   k  key the current frame     Del  delete selected key    space  play
//   ←/→  one frame               ⇧←/⇧→ one second            Esc / Enter  done

import { api, $, el, fmtTime } from "./api.js";
import { interpolate, rectPx } from "./crop.js";

let item = null;        // the timeline item being edited
let tl = null;
let keys = [];
let t = 0;              // seconds into the item
let selKey = null;      // index into keys
let media = null;       // HTMLVideoElement | HTMLImageElement
let drag = null;        // in-progress canvas gesture
let working = null;     // key shown while dragging, not yet committed
let onChange;
let saveTimer = null;
let playing = false;
let raf = null;
let view = { scale: 1 }; // canvas css px per source px

const canvas = () => $("crop-canvas");
const aspect = () => tl.aspect_w / tl.aspect_h;
const dur = () => item.duration;
const frame = () => 1 / tl.fps;
const srcW = () => media.videoWidth || media.naturalWidth || 0;
const srcH = () => media.videoHeight || media.naturalHeight || 0;

export function init(ctx) {
  onChange = ctx.onChange;
  $("crop-close").onclick = close;
  $("crop-key").onclick = keyHere;
  $("crop-del").onclick = deleteSelected;
  $("crop-reset").onclick = () => { keys = []; selKey = null; save(); renderTrack(); draw(); };

  const c = canvas();
  c.addEventListener("pointerdown", onDown);
  c.addEventListener("pointermove", onMove);
  c.addEventListener("pointerup", onUp);
  c.addEventListener("pointercancel", onUp);
  c.addEventListener("wheel", onWheel, { passive: false });

  const track = $("crop-track");
  track.addEventListener("pointerdown", (e) => {
    if (e.target.classList.contains("key")) return;
    stop();
    selKey = null;
    track.setPointerCapture(e.pointerId);
    const scrub = (ev) => seek(trackTime(ev));
    scrub(e);
    const done = () => {
      track.removeEventListener("pointermove", scrub);
      track.removeEventListener("pointerup", done);
      track.removeEventListener("pointercancel", done);
    };
    track.addEventListener("pointermove", scrub);
    track.addEventListener("pointerup", done);
    track.addEventListener("pointercancel", done);
  });

  new ResizeObserver(() => item && layout()).observe($("crop-stage"));
}

export const isOpen = () => item != null;
export const editingId = () => item?.id ?? null;

export function open(it, timeline) {
  if (item) close();
  item = it;
  tl = timeline;
  keys = it.crop_keys.map((k) => ({ ...k }));
  selKey = null;
  t = 0;
  $("crop-title").textContent = `${it.name} · ${tl.aspect_w}:${tl.aspect_h}`;
  $("crop-panel").hidden = false;
  if (it.kind === "image") {
    media = new Image();
    media.onload = () => { layout(); draw(); };
    media.src = it.media_url;
  } else {
    media = document.createElement("video");
    media.preload = "auto";
    media.muted = true;
    media.addEventListener("loadedmetadata", () => { layout(); seek(0); });
    media.addEventListener("seeked", draw);
    media.src = it.media_url;
  }
  renderTrack();
}

export function close() {
  stop();
  clearTimeout(saveTimer);
  if (saveTimer) flush();
  $("crop-panel").hidden = true;
  item = null;
  media?.removeAttribute?.("src");
  media = null;
}

function layout() {
  if (!media || !srcW()) return;
  const stage = $("crop-stage");
  const s = Math.min((stage.clientWidth - 16) / srcW(), (stage.clientHeight - 16) / srcH());
  view.scale = s;
  const dpr = window.devicePixelRatio || 1;
  const c = canvas();
  c.style.width = `${srcW() * s}px`;
  c.style.height = `${srcH() * s}px`;
  c.width = Math.round(srcW() * s * dpr);
  c.height = Math.round(srcH() * s * dpr);
  draw();
}

// ---------- time ----------

function seek(local) {
  t = Math.min(Math.max(0, local), dur());
  if (media instanceof HTMLVideoElement) {
    // Stay a hair inside the clip so the last frame is still the clip's.
    media.currentTime = item.in_t + Math.min(t, Math.max(0, dur() - frame() / 2));
  } else {
    draw();
  }
  renderTrackHead();
}

function trackTime(e) {
  const r = $("crop-track").getBoundingClientRect();
  return ((e.clientX - r.left) / r.width) * dur();
}

function play() {
  if (!(media instanceof HTMLVideoElement)) return;
  if (t >= dur() - frame()) seek(0);
  playing = true;
  media.play().catch(() => {});
  const step = () => {
    if (!playing) return;
    t = Math.min(Math.max(0, media.currentTime - item.in_t), dur());
    if (t >= dur()) { t = dur(); stop(); }
    draw();
    renderTrackHead();
    raf = requestAnimationFrame(step);
  };
  raf = requestAnimationFrame(step);
}

function stop() {
  playing = false;
  cancelAnimationFrame(raf);
  if (media instanceof HTMLVideoElement) media.pause();
}

// ---------- keys ----------

function currentKey() {
  return working ?? interpolate(keys, t, srcW(), srcH(), aspect());
}

// Snap a key to what rectPx will actually draw, so a stored key never
// asks for a frame that clamping would move.
function normalize(k) {
  const [x, y, w, h] = rectPx(k, srcW(), srcH(), aspect());
  return { t: k.t, cx: (x + w / 2) / srcW(), cy: (y + h / 2) / srcH(), h: h / srcH() };
}

function commit(k) {
  const key = normalize({ ...k, t });
  const near = keys.findIndex((x) => Math.abs(x.t - t) < frame() / 2);
  if (near >= 0) { keys[near] = { ...key, t: keys[near].t }; selKey = near; }
  else { keys.push(key); keys.sort((a, b) => a.t - b.t); selKey = keys.indexOf(key); }
  save();
  renderTrack();
}

function keyHere() { commit(currentKey()); draw(); }

function deleteSelected() {
  if (selKey == null) return;
  keys.splice(selKey, 1);
  selKey = null;
  save();
  renderTrack();
  draw();
}

function save() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(flush, 250);
}

async function flush() {
  saveTimer = null;
  if (!item) return;
  const id = item.id;
  const next = await api.put(`/api/items/${id}/crop`, { keys: keys.map(({ t, cx, cy, h }) => ({ t, cx, cy, h })) });
  const updated = next.items.find((x) => x.id === id);
  if (item && item.id === id && updated) { item = updated; tl = next; }
  onChange?.(next);
}

// ---------- canvas gestures ----------

function toSrc(e) {
  const r = canvas().getBoundingClientRect();
  return [(e.clientX - r.left) / view.scale, (e.clientY - r.top) / view.scale];
}

function onDown(e) {
  if (!media || !srcW()) return;
  stop();
  canvas().setPointerCapture(e.pointerId);
  const [px, py] = toSrc(e);
  const [x, y, w, h] = rectPx(currentKey(), srcW(), srcH(), aspect());
  const handle = 12 / view.scale;
  const corners = [[x, y], [x + w, y], [x, y + h], [x + w, y + h]];
  const onCorner = corners.some(([cx, cy]) => Math.abs(px - cx) < handle && Math.abs(py - cy) < handle);
  const cx = x + w / 2, cy = y + h / 2;
  drag = onCorner
    ? { mode: "scale", cx, cy }
    : { mode: "move", dx: px >= x && px <= x + w && py >= y && py <= y + h ? cx - px : 0,
        dy: px >= x && px <= x + w && py >= y && py <= y + h ? cy - py : 0 };
  onMove(e);
}

function onMove(e) {
  if (!media || !srcW()) return;
  const [px, py] = toSrc(e);
  if (!drag) {
    const [x, y, w, h] = rectPx(currentKey(), srcW(), srcH(), aspect());
    const handle = 12 / view.scale;
    const corner = [[x, y], [x + w, y], [x, y + h], [x + w, y + h]]
      .some(([cx, cy]) => Math.abs(px - cx) < handle && Math.abs(py - cy) < handle);
    canvas().style.cursor = corner ? "nwse-resize" : "move";
    return;
  }
  const base = currentKey();
  if (drag.mode === "move") {
    working = { ...base, cx: (px + drag.dx) / srcW(), cy: (py + drag.dy) / srcH() };
  } else {
    const hpx = Math.max(2 * Math.abs(py - drag.cy), (2 * Math.abs(px - drag.cx)) / aspect());
    working = { ...base, cx: drag.cx / srcW(), cy: drag.cy / srcH(), h: hpx / srcH() };
  }
  working = normalize(working);
  draw();
}

function onUp() {
  if (!drag) return;
  drag = null;
  if (working) { commit(working); working = null; }
  draw();
}

function onWheel(e) {
  if (!media || !srcW()) return;
  e.preventDefault();
  const k = currentKey();
  commit({ ...k, h: k.h * Math.exp(e.deltaY * 0.0015) });
  draw();
}

// ---------- drawing ----------

function draw() {
  if (!media || !srcW()) return;
  const c = canvas();
  const ctx = c.getContext("2d");
  const s = c.width / srcW();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.drawImage(media, 0, 0, c.width, c.height);

  const [x, y, w, h] = rectPx(currentKey(), srcW(), srcH(), aspect()).map((v) => v * s);
  ctx.fillStyle = "rgba(0,0,0,0.6)";
  ctx.beginPath();
  ctx.rect(0, 0, c.width, c.height);
  ctx.rect(x, y, w, h);
  ctx.fill("evenodd");

  ctx.strokeStyle = "rgba(255,255,255,0.35)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (const f of [1 / 3, 2 / 3]) {
    ctx.moveTo(x + w * f, y); ctx.lineTo(x + w * f, y + h);
    ctx.moveTo(x, y + h * f); ctx.lineTo(x + w, y + h * f);
  }
  ctx.stroke();

  const onKey = keys.some((k) => Math.abs(k.t - t) < frame() / 2);
  ctx.strokeStyle = onKey ? "#ffffff" : "#f0a63a";
  ctx.lineWidth = 2 * (window.devicePixelRatio || 1);
  ctx.strokeRect(x, y, w, h);
  const hs = 8 * (window.devicePixelRatio || 1);
  ctx.fillStyle = ctx.strokeStyle;
  for (const [cx, cy] of [[x, y], [x + w, y], [x, y + h], [x + w, y + h]]) {
    ctx.fillRect(cx - hs / 2, cy - hs / 2, hs, hs);
  }
}

function renderTrack() {
  const track = $("crop-track");
  const head = $("crop-track-head");
  track.replaceChildren(head, ...keys.map((k, i) => {
    const d = el("div", {
      class: `key${i === selKey ? " selected" : ""}`,
      title: `${fmtTime(k.t)} — drag to move, Del to delete`,
      style: { left: `${(k.t / dur()) * 100}%` },
    });
    d.addEventListener("pointerdown", (e) => {
      e.stopPropagation();
      stop();
      selKey = i;
      seek(k.t);
      renderTrack();
      const dot = track.querySelectorAll(".key")[i];
      dot.setPointerCapture(e.pointerId);
      let moved = false;
      const move = (ev) => {
        moved = true;
        const nt = Math.min(Math.max(0, trackTime(ev)), dur());
        keys[i].t = Math.min(dur(), Math.round(nt / frame()) * frame());
        dot.style.left = `${(keys[i].t / dur()) * 100}%`;
        seek(keys[i].t);
      };
      const done = () => {
        dot.removeEventListener("pointermove", move);
        dot.removeEventListener("pointerup", done);
        dot.removeEventListener("pointercancel", done);
        if (moved) {
          const k0 = keys[i];
          keys.sort((a, b) => a.t - b.t);
          selKey = keys.indexOf(k0);
          save();
          renderTrack();
        }
      };
      dot.addEventListener("pointermove", move);
      dot.addEventListener("pointerup", done);
      dot.addEventListener("pointercancel", done);
    });
    return d;
  }));
  renderTrackHead();
}

function renderTrackHead() {
  $("crop-track-head").style.left = `${(t / dur()) * 100}%`;
  $("crop-time").textContent = `${fmtTime(t)} / ${fmtTime(dur())} · ${keys.length} key${keys.length === 1 ? "" : "s"}`;
}

export function onKey(e) {
  switch (e.key) {
    case "k": keyHere(); break;
    case "Delete":
    case "Backspace": deleteSelected(); break;
    case " ": playing ? stop() : play(); break;
    case "ArrowLeft": stop(); seek(t - (e.shiftKey ? 1 : frame())); break;
    case "ArrowRight": stop(); seek(t + (e.shiftKey ? 1 : frame())); break;
    case "Escape":
    case "Enter": close(); break;
    default: return;
  }
  e.preventDefault();
}
