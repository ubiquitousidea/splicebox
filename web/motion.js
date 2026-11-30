// Pure helpers for motion analysis (see server/motion.py): no DOM, so node can
// test them. Sample i sits at times[i] and stands for the `step` seconds
// around it.

// The time ranges where motion exceeds `threshold`, as [{in_t, out_t}].
// Runs separated by less than `mergeGap` seconds are joined; runs shorter than
// `minLen` seconds are dropped. Everything is clamped to [0, duration].
export function segments(times, values, threshold, { step, duration, mergeGap = 0, minLen = 0 }) {
  const runs = [];
  let cur = null;
  for (let i = 0; i < values.length; i++) {
    if (!(values[i] > threshold)) continue;
    const a = Math.max(0, times[i] - step / 2);
    const b = Math.min(duration, times[i] + step / 2);
    if (!(b > a)) continue;
    if (cur && a - cur.out_t < mergeGap + 1e-9) {
      cur.out_t = Math.max(cur.out_t, b);
    } else {
      cur = { in_t: a, out_t: b };
      runs.push(cur);
    }
  }
  return runs.filter((r) => r.out_t - r.in_t >= minLen - 1e-9);
}

// Counts of `values` in `bins` equal bins over [lo, hi]; values outside land
// in the end bins.
export function histogram(values, bins, lo, hi) {
  const counts = new Array(bins).fill(0);
  const w = (hi - lo) / bins || 1;
  for (const v of values) {
    const b = Math.min(bins - 1, Math.max(0, Math.floor((v - lo) / w)));
    counts[b]++;
  }
  return counts;
}

// Otsu's threshold: the split of a 64-bin histogram that best separates
// "still" from "moving" samples. It works on log(v + LOG_EPS): a hard cut or a
// flash scores 20x ordinary motion, and on a linear scale Otsu would split
// those few spikes from everything else instead of still from moving.
const LOG_EPS = 1e-4;

export function otsu(values, bins = 64) {
  if (!values.length) return 0;
  const logs = values.map((v) => Math.log(Math.max(v, 0) + LOG_EPS));
  let lo = Infinity, hi = -Infinity;
  for (const v of logs) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (!(hi > lo)) return values.reduce((a, v) => Math.max(a, v), -Infinity);
  const counts = histogram(logs, bins, lo, hi);
  const w = (hi - lo) / bins;
  const total = logs.length;
  let sumAll = 0;
  for (let i = 0; i < bins; i++) sumAll += i * counts[i];
  let wB = 0, sumB = 0, best = -1, bestI = 0, bestEnd = 0;
  for (let i = 0; i < bins - 1; i++) {
    wB += counts[i];
    sumB += i * counts[i];
    if (!wB) continue;
    const wF = total - wB;
    if (!wF) break;
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const between = wB * wF * (mB - mF) ** 2;
    // Every split inside an empty gap scores the same; remember the whole
    // tied run so the threshold lands mid-gap, not hugging one cluster.
    if (between > best * (1 + 1e-9)) { best = between; bestI = bestEnd = i; }
    else if (between >= best * (1 - 1e-9)) bestEnd = i;
  }
  return Math.exp(lo + ((bestI + bestEnd) / 2 + 1) * w) - LOG_EPS;
}

// Percent of values at or below v.
export function percentile(values, v) {
  if (!values.length) return 0;
  let n = 0;
  for (const x of values) if (x <= v) n++;
  return (100 * n) / values.length;
}

// The q-quantile (0..1) of values.
export function quantile(values, q) {
  if (!values.length) return 0;
  const s = Float64Array.from(values).sort();
  return s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))];
}
