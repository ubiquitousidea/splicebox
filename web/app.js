import { $, el, toast } from "./api.js";
import { state, on, emit, loadTimelines, setTimeline, isTyping } from "./state.js";
import * as library from "./library.js";
import * as clipper from "./clipper.js";
import * as map3d from "./map3d.js";
import * as timeline from "./timeline.js";

const views = { library, clipper, map: map3d, timeline };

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
  views[name].show?.();
  emit("view", name);
}

function renderTimelineSelect() {
  const sel = $("timeline-select");
  sel.replaceChildren(
    ...state.timelines.map((t) =>
      el("option", { value: t.id, selected: t.id === state.timelineId }, t.name)),
    el("option", { value: "new" }, "+ New timeline…"),
  );
  if (state.timelineId == null) sel.value = "new";
}

async function main() {
  for (const v of Object.values(views)) v.init?.({ showView });

  for (const b of document.querySelectorAll("#tabs button")) {
    b.onclick = () => showView(b.dataset.view);
  }

  $("timeline-select").onchange = async (e) => {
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
