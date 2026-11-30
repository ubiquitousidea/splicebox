// Keyword tag chips with an inline input, shared by library cards, clipper
// clip rows and the map's selected-clip panel.
//
//   tagEditor({ tags, inherited, onSave })
//
// `tags` are the item's own tags: removable chips. `inherited` are shown dimmed
// and read-only (a source's clips' tags). `onSave(next)` gets the whole new
// list and resolves with the saved list (the server normalizes it), or with
// `{ tags, inherited }` when the inherited list can change too.
// Saves run one at a time, in order, so a slow response can't overwrite a
// newer list on the server or in the chips.
// Enter or comma adds the typed tag; Backspace in an empty input removes the
// last own tag. Suggestions come from the global <datalist id="tag-suggestions">.

import { api, el } from "./api.js";
import { on, emit } from "./state.js";

const norm = (t) => t.trim().replace(/\s+/g, " ").toLowerCase();

export function tagEditor({ tags = [], inherited = [], onSave }) {
  let own = [...tags];
  let saved = [...tags];  // what the server last confirmed
  let seq = 0;
  let queue = Promise.resolve();
  const wrap = el("div", { class: "tags" });
  // Clicks inside must not open the card or select the row around us.
  for (const type of ["click", "pointerdown", "dblclick"]) {
    wrap.addEventListener(type, (e) => e.stopPropagation());
  }

  const input = el("input", {
    class: "tag-input", list: "tag-suggestions", placeholder: "+ tag",
    "aria-label": "Add tag", size: 6,
  });

  function save(next) {
    const mine = ++seq;
    own = next;
    render();
    const run = queue.then(async () => {
      try {
        const res = await onSave(next);
        const out = Array.isArray(res) ? { tags: res } : res ?? { tags: next };
        saved = out.tags ?? next;
        if (out.inherited) inherited = out.inherited;
        // A newer save is queued; keep showing its optimistic list.
        if (mine === seq) own = saved;
        render();
        emit("tags");
      } catch (err) {
        // Later saves send their whole list, so only the newest one rolls back.
        if (mine === seq) { own = saved; render(); }
        throw err;
      }
    });
    queue = run.catch(() => {});
    return run;
  }

  function commit() {
    const parts = input.value.split(",").map(norm).filter(Boolean);
    input.value = "";
    const next = [...own];
    for (const p of parts) if (!next.includes(p)) next.push(p);
    if (next.length !== own.length) save(next);
  }

  input.addEventListener("keydown", (e) => {
    e.stopPropagation();
    if (e.key === "Enter" || e.key === ",") {
      e.preventDefault();
      commit();
    } else if (e.key === "Backspace" && !input.value && own.length) {
      save(own.slice(0, -1));
    } else if (e.key === "Escape") {
      input.value = "";
      input.blur();
    }
  });
  // Picking a datalist suggestion fires `input` with no keydown; commit it.
  input.addEventListener("input", (e) => {
    if (e.inputType === "insertReplacementText") commit();
  });
  input.addEventListener("blur", () => { if (input.value.trim()) commit(); });

  function render() {
    const chips = own.map((t) => el("span", { class: "tag" }, t,
      el("button", {
        class: "tag-x", title: `Remove “${t}”`, "aria-label": `Remove ${t}`,
        onclick: () => save(own.filter((x) => x !== t)),
      }, "×")));
    const extra = inherited.filter((t) => !own.includes(t))
      .map((t) => el("span", { class: "tag inherited", title: "From this source's clips" }, t));
    // Swap the chips around the input, never the input itself: detaching it
    // would blur it, and blur commits whatever is half-typed as a tag.
    if (input.parentNode !== wrap) wrap.append(input);
    for (const n of [...wrap.childNodes]) if (n !== input) n.remove();
    input.before(...chips, ...extra);
  }
  render();
  return wrap;
}

// The shared suggestion list: every tag in the library.
export async function refreshSuggestions() {
  const list = document.getElementById("tag-suggestions");
  if (!list) return [];
  const tags = await api.get("/api/tags");
  list.replaceChildren(...tags.map((t) => el("option", { value: t.name })));
  return tags;
}

on("tags", () => { refreshSuggestions().catch(() => {}); });
refreshSuggestions().catch(() => {});
