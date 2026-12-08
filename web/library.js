// Library: upload sources and pick one to cut clips from. Sort by capture
// date, file name or import time; tag sources; filter by tag.

import { api, upload, $, el, fmtTime, toast } from "./api.js";
import { state, emit } from "./state.js";
import { tagEditor } from "./tags.js";

let showView;
let pollTimer = null;
let sources = [];
let staleGrid = false;  // a refresh arrived while a tag box had focus

const SORT_KEY = "splicebox.librarySort";
let sort = { by: "imported", desc: true, tag: "" };
try { sort = { ...sort, ...JSON.parse(localStorage.getItem(SORT_KEY) || "{}") }; } catch {}
const saveSort = () => { try { localStorage.setItem(SORT_KEY, JSON.stringify(sort)); } catch {} };

export function init(ctx) {
  showView = ctx.showView;
  const zone = $("dropzone");
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("over");
    if (e.dataTransfer.files.length) doUpload([...e.dataTransfer.files]);
  });
  // The whole window accepts drops while the library is showing.
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    if (state.view === "library" && !zone.contains(e.target) && e.dataTransfer.files.length) {
      doUpload([...e.dataTransfer.files]);
    }
  });
  $("file-input").onchange = (e) => {
    if (e.target.files.length) doUpload([...e.target.files]);
    e.target.value = "";
  };

  $("lib-sort").value = sort.by;
  $("lib-sort").onchange = (e) => { sort.by = e.target.value; saveSort(); render(); };
  $("lib-dir").onclick = () => { sort.desc = !sort.desc; saveSort(); render(); };
  $("lib-tag").onchange = (e) => { sort.tag = e.target.value; saveSort(); render(); };
  // Tags edited in other views show up on the next show(); edits here update
  // their card in place, so typing several tags never loses the input's focus.
  // A proxy poll that lands mid-typing waits until focus leaves the tag boxes.
  $("source-grid").addEventListener("focusout", (e) => {
    if (!staleGrid || e.relatedTarget?.closest?.("#source-grid .tags")) return;
    // Let the blur's own tag commit go first.
    setTimeout(() => { if (staleGrid && !editingTags()) render(); });
  });
}

const editingTags = () => !!document.activeElement?.closest?.("#source-grid .tags");

export function show() {
  refresh();
}

export function hide() {
  clearTimeout(pollTimer);
}

async function doUpload(files) {
  const bar = $("upload-progress");
  bar.hidden = false;
  // One request per file, so one bad file doesn't sink the rest.
  let ok = 0;
  for (const [i, f] of files.entries()) {
    try {
      await upload([f], (p) => (bar.firstElementChild.style.width = `${((i + p) / files.length) * 100}%`));
      ok++;
    } catch (err) {
      toast(`${f.name}: ${err.message}`, true);
    }
  }
  bar.hidden = true;
  bar.firstElementChild.style.width = "0";
  if (ok) toast(`Uploaded ${ok} file${ok > 1 ? "s" : ""}`);
  emit("sources");
  emit("clips");
  refresh();
}

async function refresh() {
  sources = await api.get("/api/sources");
  // Rebuilding the grid would destroy the tag box being typed in.
  if (editingTags()) staleGrid = true;
  else render();
  clearTimeout(pollTimer);
  if (sources.some((s) => s.proxy_state === "pending") && state.view === "library") {
    pollTimer = setTimeout(refresh, 2000);
  }
}

const effectiveTags = (s) => [...s.tags, ...s.clip_tags];
const nameCmp = (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" });

function sorted(list) {
  const dir = sort.desc ? -1 : 1;
  const out = [...list];
  if (sort.by === "name") {
    out.sort((a, b) => dir * nameCmp(a, b) || a.id - b.id);
  } else if (sort.by === "captured") {
    const at = (s) => (s.captured_at ? Date.parse(s.captured_at) : NaN);
    out.sort((a, b) => {
      const x = at(a), y = at(b);
      // Undated sources go last whichever way the list points.
      if (Number.isNaN(x) || Number.isNaN(y)) return Number.isNaN(x) - Number.isNaN(y) || b.id - a.id;
      return dir * (x - y) || nameCmp(a, b);
    });
  } else {
    out.sort((a, b) => dir * (a.id - b.id));
  }
  return out;
}

// Returns true when the active filter tag no longer exists and was cleared.
function renderTagFilter() {
  const sel = $("lib-tag");
  const all = [...new Set(sources.flatMap(effectiveTags))].sort();
  const cleared = !!sort.tag && !all.includes(sort.tag);
  if (cleared) { sort.tag = ""; saveSort(); }
  sel.replaceChildren(el("option", { value: "" }, "All"),
    ...all.map((t) => el("option", { value: t }, t)));
  sel.value = sort.tag;
  return cleared;
}

function render() {
  staleGrid = false;
  $("lib-sort").value = sort.by;
  $("lib-dir").textContent = sort.desc ? "↓" : "↑";
  $("lib-dir").title = sort.desc ? "Newest / Z–A first (click to reverse)" : "Oldest / A–Z first (click to reverse)";
  renderTagFilter();
  const grid = $("source-grid");
  if (!sources.length) {
    $("lib-count").textContent = "";
    grid.replaceChildren(el("div", { class: "empty" }, "No media yet."));
    return;
  }
  const shown = sorted(sort.tag ? sources.filter((s) => effectiveTags(s).includes(sort.tag)) : sources);
  $("lib-count").textContent = sort.tag ? `${shown.length} of ${sources.length}` : `${sources.length} sources`;
  grid.replaceChildren(...shown.map(card));
}

function fmtDate(iso) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleString(undefined, { year: "numeric", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

// Key frames found in a video (Clipper → Key frames, or Filter clips → Frames).
function frameBadge(s) {
  if (s.kind !== "video") return null;
  const n = s.frame_count ?? 0;
  const parts = [];
  if (s.frame_object_count) parts.push(`${s.frame_object_count} with new objects`);
  if (n) parts.push(`${s.frame_reviewed_count} reviewed`);
  return el("span", {
    class: `badge${n ? "" : " dim"}`,
    title: n ? `Key frames: ${parts.join(" · ")}` : "No key frames extracted yet",
  }, `${n} frame${n === 1 ? "" : "s"}`);
}

function card(s) {
  const sub = s.kind === "image"
    ? `image · ${s.width}×${s.height}`
    : `${fmtTime(s.duration)} · ${s.width}×${s.height} · ${Math.round(s.fps)} fps${s.has_audio ? "" : " · silent"}`;
  const badge =
    s.proxy_state === "pending" ? el("span", { class: "badge warn" }, "preparing proxy…") :
    s.proxy_state === "error" ? el("span", { class: "badge warn" }, "proxy failed") :
    el("span", { class: "badge" }, `${s.clip_count} clip${s.clip_count === 1 ? "" : "s"}`);

  let armed = false;
  const del = el("button", {
    class: "del", title: "Delete source and its clips",
    onclick: async (e) => {
      e.stopPropagation();
      if (!armed) {
        armed = true;
        del.textContent = "delete?";
        setTimeout(() => { armed = false; del.textContent = "✕"; }, 2500);
        return;
      }
      await api.del(`/api/sources/${s.id}`);
      if (state.sourceId === s.id) state.sourceId = null;
      emit("sources");
      emit("clips");
      emit("timeline", null);
      refresh();
    },
  }, "✕");

  const node = el("div", {
    class: "card",
    onclick: () => { state.sourceId = s.id; showView("clipper"); },
  },
    el("div", { class: "thumb", style: { backgroundImage: `url(/api/sources/${s.id}/filmstrip.jpg?n=1)` } }),
    el("div", { class: "meta" },
      el("div", { class: "name", title: s.name }, s.name),
      el("div", { class: "sub" }, sub),
      el("div", { class: "sub", title: s.captured_at ? "Capture date from the file's metadata" : "No capture date in the file's metadata" },
        s.captured_at ? `captured ${fmtDate(s.captured_at)}` : `imported ${fmtDate(s.created_at)}`),
      el("div", { class: "badges" }, badge, frameBadge(s)),
      tagEditor({
        tags: s.tags, inherited: s.clip_tags,
        onSave: async (tags) => {
          const out = await api.put(`/api/sources/${s.id}/tags`, { tags });
          const fresh = { tags: out.tags, clip_tags: out.clip_tags };
          // A poll may have replaced `sources` since this card was built.
          Object.assign(s, fresh);
          const cur = sources.find((x) => x.id === s.id);
          if (cur) Object.assign(cur, fresh);
          // The filtered tag is gone: show everything again. Or the grid was
          // rebuilt from a poll taken before this save landed.
          if (renderTagFilter() || !node.isConnected) {
            if (editingTags()) staleGrid = true;
            else render();
          }
          return { tags: out.tags, inherited: out.clip_tags };
        },
      })),
    del,
  );
  return node;
}
