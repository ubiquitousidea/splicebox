// Library: upload sources and pick one to cut clips from.

import { api, upload, $, el, fmtTime, toast } from "./api.js";
import { state, emit } from "./state.js";

let showView;
let pollTimer = null;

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
}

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
  const sources = await api.get("/api/sources");
  const grid = $("source-grid");
  if (!sources.length) {
    grid.replaceChildren(el("div", { class: "empty" }, "No media yet."));
    return;
  }
  grid.replaceChildren(...sources.map(card));
  clearTimeout(pollTimer);
  if (sources.some((s) => s.proxy_state === "pending") && state.view === "library") {
    pollTimer = setTimeout(refresh, 2000);
  }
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

  return el("div", {
    class: "card",
    onclick: () => { state.sourceId = s.id; showView("clipper"); },
  },
    el("div", { class: "thumb", style: { backgroundImage: `url(/api/sources/${s.id}/filmstrip.jpg?n=1)` } }),
    el("div", { class: "meta" },
      el("div", { class: "name", title: s.name }, s.name),
      el("div", { class: "sub" }, sub),
      el("div", {}, badge)),
    del,
  );
}
