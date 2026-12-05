import { $, el, toast } from "./api.js";
import { state, on, emit, loadTimelines, setTimeline, isTyping } from "./state.js";
import * as library from "./library.js";
import * as clipper from "./clipper.js";
import * as timeline from "./timeline.js";

const views = { library, clipper, map: null, timeline };
let mapLoad = null;

function ensureMap() {
  if (views.map) return Promise.resolve(views.map);
  if (!mapLoad) {
    mapLoad = import("./map3d.js").then((mod) => {
      views.map = mod;
      mod.init?.({ showView });
      return mod;
    }).catch((err) => {
      mapLoad = null;
      $("map-status").textContent = "Filter clips unavailable (could not load Three.js).";
      toast(`Filter clips failed to load: ${err.message}`, true);
      return null;
    });
  }
  return mapLoad;
}

export function showView(name) {
  if (state.view === name) return;
  views[state.view]?.hide?.();
  state.view = name;
  for (const b of document.querySelectorAll("#tabs button")) {
    b.classList.toggle("active", b.dataset.view === name);
  }
  for (const v of document.querySelectorAll(".view")) {
    v.classList.toggle("active", v.id === `view-${name}`);
  }
  if (name === "map" && !views.map) {
    ensureMap().then((mod) => {
      if (mod && state.view === "map") mod.show?.();
    });
  } else {
    views[name]?.show?.();
  }
  emit("view", name);
}

function renderTimelineSelect() {
  const sel = $("timeline-select");
  const opts = state.timelines.map((t) =>
    el("option", { value: t.id, selected: t.id === state.timelineId }, t.name));
  if (state.timelineId == null) {
    opts.unshift(el("option", { value: "", selected: true, disabled: true }, "No timeline"));
  }
  opts.push(el("option", { value: "new" }, "+ New timeline…"));
  sel.replaceChildren(...opts);
}

async function main() {
  for (const v of Object.values(views)) v?.init?.({ showView });

  for (const b of document.querySelectorAll("#tabs button")) {
    b.onclick = () => showView(b.dataset.view);
  }

  $("timeline-select").onchange = async (e) => {
    if (!e.target.value) return;
    if (e.target.value === "new") {
      await timeline.createTimeline();
      showView("timeline");
    } else {
      setTimeline(Number(e.target.value));
    }
  };
  on("timelines", renderTimelineSelect);

  // A focused button would also take space/Enter, so e.g. space after
  // clicking "Export movie" would start a second export. Shortcuts own the keys.
  document.addEventListener("click", (e) => {
    if (e.target.closest("button")) e.target.closest("button").blur();
  });

  document.addEventListener("keydown", (e) => {
    if (isTyping(e) || e.metaKey || e.ctrlKey || e.altKey) return;
    views[state.view]?.onKey?.(e);
  });

  window.addEventListener("unhandledrejection", (e) => toast(e.reason?.message || String(e.reason), true));

  await loadTimelines();
  views.library.show();
}

main();
