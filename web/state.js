// State shared across views, plus a small event bus.
//
// Events:
//   "timelines"  the list of timelines (or the active one) changed
//   "timeline"   the active timeline's contents changed (detail: timeline)
//   "clips"      clips were created, edited or deleted
//   "sources"    sources were uploaded or deleted
//   "view"       a view was activated (detail: view name)
//   "tags"       a source's or clip's tags were saved (refreshes suggestions)

import { api } from "./api.js";

export const state = {
  view: "library",
  sourceId: null,
  timelineId: null,
  timelines: [],
};

const bus = new EventTarget();
export const on = (name, fn) => bus.addEventListener(name, (e) => fn(e.detail));
export const emit = (name, detail) => bus.dispatchEvent(new CustomEvent(name, { detail }));

const LS_KEY = "splicebox.timelineId";

export async function loadTimelines() {
  state.timelines = await api.get("/api/timelines");
  let saved = null;
  try { saved = Number(localStorage.getItem(LS_KEY)); } catch {}
  const ids = state.timelines.map((t) => t.id);
  if (!ids.includes(state.timelineId)) {
    state.timelineId = ids.includes(saved) ? saved : ids[0] ?? null;
  }
  emit("timelines");
}

export function setTimeline(id) {
  state.timelineId = id;
  try { localStorage.setItem(LS_KEY, String(id)); } catch {}
  emit("timelines");
}

// Make sure there's a timeline to add to, creating a default one if needed.
export async function ensureTimeline() {
  if (state.timelineId != null) return state.timelineId;
  const tl = await api.post("/api/timelines", { name: "Timeline 1" });
  await loadTimelines();
  setTimeline(tl.id);
  return tl.id;
}

export async function addClipToTimeline(clipId) {
  const id = await ensureTimeline();
  const tl = await api.post(`/api/timelines/${id}/items`, { clip_id: clipId });
  emit("timeline", tl);
  return tl;
}

// Text inputs keep their keys; shortcuts must not fire while typing.
export function isTyping(e) {
  const t = e.target;
  return t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement ||
    t instanceof HTMLSelectElement || t?.isContentEditable;
}

// A new timeline of these clips in the order they were filmed, with a
// cross-fade at every join (the server sorts and clamps). Becomes the active one.
export async function buildChronoTimeline(clipIds) {
  const tl = await api.post("/api/timelines/from-clips", { clip_ids: clipIds });
  await loadTimelines();
  setTimeline(tl.id);
  emit("timeline", tl);
  return tl;
}
