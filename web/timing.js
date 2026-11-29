// Mirror of server/timing.py: which items are visible at output time t.
// The server already sends each item's `start` and its clamped `xfade_in`,
// so only `active` is needed here.

export function active(items, t) {
  const layers = [];
  items.forEach((it, index) => {
    if (it.start <= t && t < it.start + it.duration) {
      layers.push({ index, localT: t - it.start, weight: 1 });
    }
  });
  if (layers.length === 2) {
    const [back, front] = layers;
    const fade = items[front.index].xfade_in;
    const alpha = fade > 0 ? Math.min(1, Math.max(0, front.localT / fade)) : 1;
    back.weight = 1 - alpha;
    front.weight = alpha;
  }
  return layers;
}
