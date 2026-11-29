// Clipper: scrub a source on a thumbnail filmstrip, mark in/out, extract clips.
//   i  in point at playhead     o  out point at playhead     e  extract clip
//   space  play/pause           ←/→ one frame                ⇧←/⇧→ one second

import { api, $, el, fmtTime, toast } from "./api.js";
import { state, on, emit, addClipToTimeline } from "./state.js";
import { tagEditor } from "./tags.js";

let src = null;        // the open source
let clips = [];
let inT = null;
let outT = null;
let raf = null;
let proxyTimer = null;
let stripTimer = null;
let lastStripKey = null;
let openSeq = 0;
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
}

export async function show() {
  if (state.sourceId == null) {
    showEmpty("Open a source from the Library.");
    return;
  }
  if (!src || src.id !== state.sourceId) await open(state.sourceId);
  if (state.view === "clipper") tick();
}

export function hide() {
  openSeq++;
  cancelAnimationFrame(raf);
  clearTimeout(proxyTimer);
  clearTimeout(stripTimer);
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
  loadFilmstrip();
  loadClips();
  renderMarks();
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
