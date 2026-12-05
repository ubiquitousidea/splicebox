// Timeline: clip nodes laid out in time, cross-fades between them, a canvas
// preview, per-timeline output settings and export.
//
// Track interactions:
//   drag a node        reorder             double-click a node   edit its crop
//   click a pill       add a cross-fade    drag a pill           change its length
//   double-click pill  back to a cut       click the ruler       move the playhead
// Keys: space play · ←/→ frame · Delete remove selected · c or Enter crop selected

import { api, $, el, fmtTime, toast } from "./api.js";
import { state, on, loadTimelines, setTimeline } from "./state.js";
import { Preview } from "./preview.js";
import * as cropper from "./cropper.js";

let tl = null;
let preview;
let pps = 60;           // track pixels per second
let selectedId = null;
let exportTimer = null;
let stale = true;
let draggingXfade = false;
let lastClick = { id: null, at: 0 };
const DEFAULT_XFADE = 0.5;

export function init() {
  preview = new Preview($("preview-canvas"), onTime);
  $("pv-play").onclick = () => preview.toggle();
  $("tl-form").onsubmit = saveSettings;
  $("tl-new").onclick = () => createTimeline();
  $("tl-export").onclick = startExport;

  let armed = false;
  let armTimer = null;
  $("tl-delete").onclick = async () => {
    if (!tl) return;
    if (!armed) {
      armed = true;
      $("tl-delete").textContent = "Really delete?";
      clearTimeout(armTimer);
      armTimer = setTimeout(() => { armed = false; $("tl-delete").textContent = "Delete"; }, 2500);
      return;
    }
    armed = false;
    clearTimeout(armTimer);
    $("tl-delete").textContent = "Delete";
    cropper.close();
    await api.del(`/api/timelines/${tl.id}`);
    state.timelineId = null;
    await loadTimelines();
  };

  const ruler = $("track-ruler");
  const scrub = (e) => {
    const r = ruler.getBoundingClientRect();
    preview.seek((e.clientX - r.left) / pps);
  };
  ruler.addEventListener("pointerdown", (e) => {
    preview.stop();
    ruler.setPointerCapture(e.pointerId);
    scrub(e);
    const move = (ev) => scrub(ev);
    const done = () => {
      ruler.removeEventListener("pointermove", move);
      ruler.removeEventListener("pointerup", done);
      ruler.removeEventListener("pointercancel", done);
    };
    ruler.addEventListener("pointermove", move);
    ruler.addEventListener("pointerup", done);
    ruler.addEventListener("pointercancel", done);
  });
  $("track").addEventListener("pointerdown", (e) => {
    if (e.target === $("track")) { selectedId = null; render(); }
  });

  new ResizeObserver(() => state.view === "timeline" && render()).observe($("track-wrap"));

  cropper.init({
    onChange: (next) => {
      if (next && next.id === state.timelineId) apply(next);
    },
  });

  on("timelines", () => {
    if (cropper.isOpen() && tl && tl.id !== state.timelineId) cropper.close();
    stale = true;
    if (state.view === "timeline") load();
  });
  on("timeline", (next) => {
    if (next && next.id === state.timelineId) {
      if (state.view === "timeline") apply(next); else { tl = next; stale = true; }
    } else {
      stale = true;
      if (state.view === "timeline") load();
    }
  });
}

export function show() {
  if (stale || !tl || tl.id !== state.timelineId) load(); else render();
}

export function hide() {
  cropper.close();
  preview.stop();
  clearTimeout(exportTimer);
}

export async function createTimeline() {
  const n = state.timelines.length + 1;
  const created = await api.post("/api/timelines", { name: `Timeline ${n}` });
  await loadTimelines();
  setTimeline(created.id);
  return created;
}

async function load() {
  stale = false;
  if (cropper.isOpen() && (!tl || tl.id !== state.timelineId)) cropper.close();
  if (state.timelineId == null) {
    tl = null;
    preview.setTimeline(null);
    loadExports();
    render();
    return;
  }
  apply(await api.get(`/api/timelines/${state.timelineId}`));
  loadExports();
}

function apply(next) {
  tl = next;
  preview.setTimeline(tl);
  render();
}

// ---------- settings ----------

function fillForm() {
  const f = $("tl-form");
  $("tl-none").hidden = !!tl;
  f.hidden = !tl;
  $("tl-delete").disabled = !tl;
  $("tl-export").disabled = !tl || !tl.items.length;
  if (!tl) return;
  if (!f.contains(document.activeElement)) {
    f.name.value = tl.name;
    const aspect = `${tl.aspect_w}:${tl.aspect_h}`;
    if (![...f.aspect.options].some((o) => o.value === aspect)) {
      f.aspect.append(el("option", { value: aspect }, aspect));
    }
    f.aspect.value = aspect;
    f.height.value = String(tl.height);
    f.fps.value = String(tl.fps);
  }
  $("tl-size").textContent = `${tl.width}×${tl.height_px} · ${fmtTime(tl.total)}`;
}

async function saveSettings(e) {
  e.preventDefault();
  if (!tl) return;
  const f = e.target;
  const [aw, ah] = f.aspect.value.split(":").map(Number);
  const next = await api.patch(`/api/timelines/${tl.id}`, {
    name: f.name.value.trim() || "Untitled",
    aspect_w: aw, aspect_h: ah,
    height: Number(f.height.value), fps: Number(f.fps.value),
  });
  document.activeElement?.blur();
  apply(next);
  await loadTimelines();
  toast("Timeline saved");
}

// ---------- track ----------

function fitScale() {
  const avail = $("track-wrap").clientWidth - 60;
  pps = tl && tl.total > 0 ? Math.min(200, Math.max(8, avail / tl.total)) : 60;
}

// Client-side relayout while dragging a transition: timing.py's rules.
function relayout(items, fps) {
  const frame = 1 / fps;
  let t = 0;
  items.forEach((it, i) => {
    if (i === 0) { it.xfade_in = 0; it.start = 0; return; }
    const prev = items[i - 1];
    const cap = Math.min(prev.duration - prev.xfade_in, it.duration) - frame;
    it.xfade_in = Math.max(0, Math.min(it.xfade_in, cap));
    t = prev.start + prev.duration - it.xfade_in;
    it.start = t;
  });
  const last = items[items.length - 1];
  return last ? last.start + last.duration : 0;
}

function render() {
  fillForm();
  const track = $("track");
  const ruler = $("track-ruler");
  if (!tl) {
    track.replaceChildren(el("div", { class: "empty" }, "Create a timeline to start editing."));
    ruler.replaceChildren();
    return;
  }
  if (!draggingXfade) fitScale();
  const width = Math.max(tl.total * pps + 200, $("track-wrap").clientWidth);
  track.style.width = ruler.style.width = `${width}px`;

  if (!tl.items.length) {
    track.replaceChildren(el("div", { class: "empty" },
      "Empty timeline. Add clips from the Clipper (+TL) or Filter clips (double-click)."));
  } else {
    const nodes = [];
    let lane = 0;
    tl.items.forEach((it, i) => {
      lane = i > 0 && it.xfade_in > 0 ? 1 - lane : 0;
      nodes.push(node(it, i, lane));
      if (i > 0) nodes.push(...transition(it, i));
    });
    track.replaceChildren(...nodes);
  }

  // Ruler: the smallest round step that leaves ~60 px between ticks.
  const step = [0.5, 1, 2, 5, 10, 15, 30, 60, 120].find((s) => s * pps >= 60) ?? 300;
  const ticks = [];
  for (let s = 0; s * pps < width; s += step) {
    ticks.push(el("div", { class: "tick mono", style: { left: `${s * pps}px` } }, fmtTime(s).replace(/\.00$/, "")));
  }
  ruler.replaceChildren(...ticks);
  onTime(preview.t);
}

function node(it, index, lane) {
  const n = el("div", {
    class: `node${lane ? " lane1" : ""}${it.id === selectedId ? " selected" : ""}`,
    title: `${it.name} · ${it.duration.toFixed(2)} s — drag to reorder, double-click to crop`,
    style: {
      left: `${it.start * pps}px`,
      width: `${Math.max(6, it.duration * pps)}px`,
      backgroundImage: `url(${it.thumb_url})`,
    },
  },
    it.crop_keys.length ? el("span", { class: "cropmark", title: `${it.crop_keys.length} crop key(s)` }, "◱") : null,
    el("div", { class: "label" }, `${it.name} · ${it.duration.toFixed(1)}s`),
    el("button", {
      class: "x", title: "Remove from timeline",
      onpointerdown: (e) => e.stopPropagation(),
      onclick: (e) => { e.stopPropagation(); removeItem(it.id); },
    }, "✕"),
  );
  n.addEventListener("pointerdown", (e) => dragNode(e, n, index));
  return n;
}

function transition(it, i) {
  const out = [];
  if (it.xfade_in > 0) {
    out.push(el("div", {
      class: "xfade-zone",
      style: { left: `${it.start * pps}px`, width: `${it.xfade_in * pps}px` },
    }));
  }
  const center = (it.start + it.xfade_in / 2) * pps;
  const pill = el("div", {
    class: `xfade${it.xfade_in > 0 ? "" : " cut"}`,
    style: { left: `${center - 30}px`, width: "60px" },
    title: it.xfade_in > 0
      ? "Cross-fade: drag to change length, double-click for a cut"
      : "Cut: click to add a cross-fade",
  }, el("span", { class: "pill" }, it.xfade_in > 0 ? `✕ ${it.xfade_in.toFixed(2)}s` : "cut"));

  pill.addEventListener("dblclick", (e) => {
    e.stopPropagation();
    setXfade(i, 0);
  });
  pill.addEventListener("pointerdown", (e) => {
    e.stopPropagation();
    e.preventDefault();
    // Listeners live on window: render() replaces this pill mid-drag.
    const x0 = e.clientX;
    const start = it.xfade_in;
    const dragPps = pps;
    let moved = false;
    const move = (ev) => {
      const dx = ev.clientX - x0;
      if (Math.abs(dx) > 3) moved = true;
      if (!moved) return;
      draggingXfade = true;
      // The pill sits at the middle of the overlap, which moves left by half
      // the change in length; dragging left by d lengthens the fade by 2d.
      tl.items[i].xfade_in = Math.max(0, start - (2 * dx) / dragPps);
      tl.total = relayout(tl.items, tl.fps);
      render();
    };
    const cleanup = () => {
      draggingXfade = false;
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", cancel);
    };
    const up = () => {
      cleanup();
      if (moved) saveItems(tl.items);
      else if (start === 0) setXfade(i, DEFAULT_XFADE);
    };
    const cancel = () => {
      cleanup();
      if (moved) {
        tl.items[i].xfade_in = start;
        tl.total = relayout(tl.items, tl.fps);
        render();
      }
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", cancel);
  });
  out.push(pill);
  return out;
}

function dragNode(e, n, index) {
  if (e.button !== 0) return;
  e.preventDefault();
  n.setPointerCapture(e.pointerId);
  const x0 = e.clientX;
  const trackLeft = () => $("track").getBoundingClientRect().left;
  let dragging = false;
  let marker = null;
  let dropAt = index;

  const move = (ev) => {
    const dx = ev.clientX - x0;
    if (!dragging && Math.abs(dx) < 4) return;
    dragging = true;
    n.classList.add("dragging");
    n.style.transform = `translateX(${dx}px)`;
    const x = (ev.clientX - trackLeft()) / pps;
    // Drop slot: before the first item whose middle is right of the pointer.
    dropAt = tl.items.findIndex((it) => it.start + it.duration / 2 > x);
    if (dropAt === -1) dropAt = tl.items.length;
    const boundary = dropAt < tl.items.length ? tl.items[dropAt].start : tl.total;
    if (!marker) { marker = el("div", { class: "drop-marker" }); $("track").append(marker); }
    marker.style.left = `${boundary * pps - 1}px`;
  };
  const cleanup = () => {
    n.removeEventListener("pointermove", move);
    n.removeEventListener("pointerup", up);
    n.removeEventListener("pointercancel", cancel);
    marker?.remove();
    n.classList.remove("dragging");
    n.style.transform = "";
  };
  const cancel = () => {
    cleanup();
    if (dragging) render();
  };
  const up = () => {
    cleanup();
    const it = tl.items[index];
    if (!dragging) {
      // A click re-renders the track, which would swallow a native dblclick.
      const now = performance.now();
      if (lastClick.id === it.id && now - lastClick.at < 400) {
        lastClick = { id: null, at: 0 };
        openCrop(it.id);
        return;
      }
      lastClick = { id: it.id, at: now };
      selectedId = it.id;
      preview.stop();
      if (preview.t < it.start || preview.t >= it.start + it.duration) preview.seek(it.start + it.xfade_in);
      render();
      return;
    }
    const items = [...tl.items];
    const [moved] = items.splice(index, 1);
    items.splice(dropAt > index ? dropAt - 1 : dropAt, 0, moved);
    if (items.every((x, i) => x === tl.items[i])) { render(); return; }
    saveItems(items);
  };
  n.addEventListener("pointermove", move);
  n.addEventListener("pointerup", up);
  n.addEventListener("pointercancel", cancel);
}

async function saveItems(items) {
  const next = await api.put(`/api/timelines/${tl.id}/items`, {
    items: items.map((it) => ({ id: it.id, clip_id: it.clip_id, xfade_in: it.xfade_in })),
  });
  apply(next);
}

function setXfade(i, x) {
  const items = tl.items.map((it) => ({ ...it }));
  items[i].xfade_in = x;
  saveItems(items);
}

function removeItem(id) {
  if (cropper.editingId?.() === id) cropper.close();
  if (selectedId === id) selectedId = null;
  saveItems(tl.items.filter((it) => it.id !== id));
}

function openCrop(id) {
  const it = tl.items.find((x) => x.id === id);
  if (!it) return;
  preview.stop();
  selectedId = id;
  cropper.open(it, tl);
}

function onTime(t) {
  $("pv-time").textContent = `${fmtTime(t)} / ${fmtTime(tl?.total ?? 0)}`;
  $("pv-play").textContent = preview.playing ? "❚❚" : "▶";
  $("track-head").style.left = `${t * pps}px`;
  $("track-head").style.display = tl && tl.items.length ? "block" : "none";
  // Keep the playhead in view while playing.
  if (preview.playing) {
    const wrap = $("track-wrap");
    const x = t * pps;
    if (x < wrap.scrollLeft || x > wrap.scrollLeft + wrap.clientWidth - 40) wrap.scrollLeft = x - 40;
  }
}

// ---------- export ----------

async function startExport() {
  if (!tl) return;
  await api.post(`/api/timelines/${tl.id}/export`);
  toast("Export started");
  loadExports();
}

async function loadExports() {
  clearTimeout(exportTimer);
  if (!tl) { $("export-list").replaceChildren(); return; }
  const id = tl.id;
  const list = await api.get(`/api/timelines/${id}/exports`);
  if (!tl || tl.id !== id) return;
  $("export-list").replaceChildren(...list.slice(0, 6).map((e) => {
    const when = new Date(e.created_at).toLocaleTimeString();
    if (e.state === "done") {
      return el("li", {}, `✓ ${when} `, el("a", { href: e.download_url, download: "" }, "download"));
    }
    if (e.state === "error") return el("li", {}, `${when} `, el("span", { class: "err" }, e.error));
    const pct = e.total ? Math.round((e.done / e.total) * 100) : 0;
    return el("li", {}, `${when} rendering… ${pct}%`,
      el("div", { class: "bar" }, el("div", { style: { width: `${pct}%` } })));
  }));
  if (list.some((e) => e.state === "running") && state.view === "timeline") {
    exportTimer = setTimeout(loadExports, 1000);
  }
}

// ---------- keys ----------

export function onKey(e) {
  if (cropper.isOpen()) { cropper.onKey(e); return; }
  if (!tl) return;
  const frame = 1 / tl.fps;
  switch (e.key) {
    case " ": preview.toggle(); break;
    case "ArrowLeft": preview.stop(); preview.seek(preview.t - (e.shiftKey ? 1 : frame)); break;
    case "ArrowRight": preview.stop(); preview.seek(preview.t + (e.shiftKey ? 1 : frame)); break;
    case "Home": preview.stop(); preview.seek(0); break;
    case "Delete":
    case "Backspace": if (selectedId != null) removeItem(selectedId); break;
    case "c":
    case "Enter": if (selectedId != null) openCrop(selectedId); break;
    default: return;
  }
  e.preventDefault();
}
