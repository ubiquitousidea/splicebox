// Clipper: scrub a source on a thumbnail filmstrip, mark in/out, extract clips.
//   i  in point at playhead     o  out point at playhead     e  extract clip
//   space  play/pause           ←/→ one frame                ⇧←/⇧→ one second

import { api, $, el, fmtTime, toast } from "./api.js";
import { state, on, emit, addClipToTimeline } from "./state.js";

let src = null;        // the open source
let clips = [];
let inT = null;
let outT = null;
let raf = null;
let proxyTimer = null;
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
    if (!src || src.kind !== "video") return;
    const r = strip.getBoundingClientRect();
    const f = Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1);
    v.currentTime = f * src.duration;
  };
  strip.addEventListener("pointerdown", (e) => {
    scrubbing = true;
    strip.setPointerCapture(e.pointerId);
    v.pause();
    seekFromEvent(e);
  });
  strip.addEventListener("pointermove", (e) => scrubbing && seekFromEvent(e));
  strip.addEventListener("pointerup", () => (scrubbing = false));

  new ResizeObserver(() => src && loadFilmstrip()).observe(strip);
  on("clips", () => state.view === "clipper" && src && loadClips());
}

export async function show() {
  if (state.sourceId == null) {
    showEmpty("Open a source from the Library.");
    return;
  }
  if (!src || src.id !== state.sourceId) await open(state.sourceId);
  tick();
}

export function hide() {
  cancelAnimationFrame(raf);
  clearTimeout(proxyTimer);
  video().pause();
}

function showEmpty(msg) {
  src = null;
  $("clip-empty").textContent = msg;
  $("clip-empty").hidden = false;
  video().hidden = true;
  $("clip-image").hidden = true;
  $("clip-list").replaceChildren();
  $("clipper-title").textContent = "Clips";
  $("filmstrip-img").style.backgroundImage = "";
}

async function open(id) {
  src = await api.get(`/api/sources/${id}`);
  inT = outT = null;
  $("clipper-title").textContent = src.name;
  const v = video();
  const img = $("clip-image");
  if (src.kind === "image") {
    v.hidden = true;
    v.removeAttribute("src");
    img.hidden = false;
    img.src = `/api/sources/${id}/media`;
    $("clip-empty").hidden = true;
  } else if (!src.playable) {
    v.hidden = true;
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
  const strip = $("filmstrip");
  const width = strip.clientWidth || 800;
  const tileW = Math.max(24, (90 * src.width) / src.height);
  const n = src.kind === "image" ? 1 : Math.max(8, Math.min(120, Math.round(width / tileW)));
  const meta = await api.get(`/api/sources/${src.id}/filmstrip?n=${n}`);
  $("filmstrip-img").style.backgroundImage = `url(${meta.url})`;
  // A single still is shown at its own aspect, repeated across the strip.
  $("filmstrip-img").style.backgroundSize = src.kind === "image" ? "auto 100%" : "100% 100%";
  $("filmstrip-img").style.backgroundRepeat = src.kind === "image" ? "repeat-x" : "no-repeat";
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
    if (v && v !== c.name) {
      await api.patch(`/api/clips/${c.id}`, { name: v });
      emit("clips");
    }
  });
  return el("li", {
    onclick: () => {
      if (src.kind !== "video") return;
      inT = c.in_t;
      outT = c.out_t;
      video().currentTime = c.in_t;
      renderMarks();
    },
  },
    el("img", { src: `${c.thumb_url}?v=${c.in_t}-${c.out_t}`, loading: "lazy" }),
    el("div", {}, name,
      el("div", { class: "sub mono" },
        src.kind === "video" ? `${fmtTime(c.in_t)} → ${fmtTime(c.out_t)}` : `${c.duration.toFixed(1)} s still`)),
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
    if (src && src.kind === "video") {
      const t = video().currentTime;
      $("filmstrip-head").style.left = `${(t / src.duration) * 100}%`;
      $("clip-time").textContent = `${fmtTime(t)} / ${fmtTime(src.duration)}`;
    } else {
      $("filmstrip-head").style.left = "-10px";
      $("clip-time").textContent = src ? "still image" : "";
    }
    raf = requestAnimationFrame(step);
  };
  step();
}

function togglePlay() {
  const v = video();
  if (!src || src.kind !== "video") return;
  if (v.paused) v.play(); else v.pause();
}

async function extract() {
  if (!src || src.kind !== "video") return;
  const a = inT ?? 0;
  const b = outT ?? src.duration;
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
  if (!src || src.kind !== "video") return;
  const v = video();
  const frame = 1 / (src.fps || 30);
  switch (e.key) {
    case "i":
      inT = v.currentTime;
      if (outT != null && outT <= inT) outT = null;
      renderMarks();
      break;
    case "o":
      outT = v.currentTime;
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
