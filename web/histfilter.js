// A histogram with min / max handles, used by the Filter clips bar for clip
// length and source size. The value axis is logarithmic because both are
// heavily skewed: a few long clips or huge files would otherwise squash
// everything else into the first bins.
//
// The pure helpers at the top have no DOM, so node can test them.

import { histogram } from "./motion.js";
import { fitCanvas, cssVar } from "./api.js";

const BINS = 48;
const EDGE = 0.01; // a handle dragged this close to its end clears that bound

// [lo, hi] spanning the positive values, padded a little on a log scale, so
// the smallest and largest values don't sit on the canvas edge.
export function logDomain(values) {
  let lo = Infinity, hi = -Infinity;
  for (const v of values) {
    if (!(v > 0) || !Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (!(hi >= lo)) return [1, 10];
  if (hi / lo < 2) { lo /= 1.5; hi *= 1.5; }
  const a = Math.log(lo), b = Math.log(hi), pad = (b - a) * 0.04;
  return [Math.exp(a - pad), Math.exp(b + pad)];
}

// Where v sits across the domain, 0..1 (clamped).
export function toFrac(v, [lo, hi]) {
  if (!(v > 0)) return 0;
  const f = (Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo));
  return Math.min(1, Math.max(0, f));
}

export function fromFrac(f, [lo, hi]) {
  return Math.exp(Math.log(lo) + f * (Math.log(hi) - Math.log(lo)));
}

// Counts in `bins` log-spaced bins over the domain; out-of-range values land in the end bins.
export function logCounts(values, bins, [lo, hi]) {
  const logs = [];
  for (const v of values) logs.push(Math.log(v > 0 ? v : lo));
  return histogram(logs, bins, Math.log(lo), Math.log(hi));
}

// v rounded to `n` significant figures.
export function roundSig(v, n = 2) {
  if (!(v > 0)) return v;
  const p = 10 ** (Math.floor(Math.log10(v)) - n + 1);
  return Number((Math.round(v / p) * p).toPrecision(n + 1));
}

// The control. `round` turns a dragged value into the stored one; `onChange`
// gets ("lo" | "hi", value-or-null), null meaning that bound is off.
export function rangeHistogram({ canvas, round = (v) => v, onChange }) {
  let st = null; // { all, passing, lo, hi, dom }
  let drag = null;

  const fracOf = (e) => {
    const r = canvas.getBoundingClientRect();
    return r.width ? Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) : 0;
  };
  const loF = () => (st.lo == null ? 0 : toFrac(st.lo, st.dom));
  const hiF = () => (st.hi == null ? 1 : toFrac(st.hi, st.dom));

  const move = (e) => {
    let f = fracOf(e);
    if (drag === "lo") {
      f = Math.min(f, hiF());
      st.lo = f <= EDGE ? null : round(fromFrac(f, st.dom));
      onChange("lo", st.lo);
    } else {
      f = Math.max(f, loF());
      st.hi = f >= 1 - EDGE ? null : round(fromFrac(f, st.dom));
      onChange("hi", st.hi);
    }
  };

  canvas.addEventListener("pointerdown", (e) => {
    if (!st || e.button !== 0 || !st.all.length) return;
    e.preventDefault();
    const f = fracOf(e), a = loF(), b = hiF();
    // The nearer handle; when they coincide, the side the pointer is on.
    drag = Math.abs(f - a) < Math.abs(f - b) || (a === b && f < a) ? "lo" : "hi";
    canvas.setPointerCapture(e.pointerId);
    move(e);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (drag && canvas.hasPointerCapture(e.pointerId)) move(e);
  });
  const end = () => (drag = null);
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);

  function draw(all, passing, lo, hi) {
    // Keep the domain while dragging, so the axis doesn't slide under the pointer.
    const dom = drag && st ? st.dom : logDomain(all);
    st = { all, passing, lo, hi, dom };
    const [W, H, dpr] = fitCanvas(canvas);
    const g = canvas.getContext("2d");
    g.clearRect(0, 0, W, H);
    if (!all.length) {
      g.fillStyle = cssVar("--muted") || "#8b929c";
      g.font = `${11 * dpr}px system-ui, sans-serif`;
      g.fillText("no data", 6 * dpr, H / 2 + 4 * dpr);
      return;
    }
    const total = logCounts(all, BINS, dom);
    const shown = logCounts(passing, BINS, dom);
    // Square-root heights, as in the clipper's motion histogram, so sparse
    // tails stay visible next to a tall pile.
    const top = Math.sqrt(Math.max(...total, 1));
    const bw = W / BINS;
    const a = loF() * W, b = hiF() * W;
    const inside = cssVar("--accent-2") || "#3aa0f0";
    const outside = cssVar("--muted") || "#8b929c";
    for (let i = 0; i < BINS; i++) {
      const x = i * bw + 0.5, w = Math.max(1, bw - 1), mid = (i + 0.5) * bw;
      const ht = (Math.sqrt(total[i]) / top) * (H - 2 * dpr);
      g.fillStyle = "#ffffff1c";
      g.fillRect(x, H - ht, w, ht);
      const hs = (Math.sqrt(shown[i]) / top) * (H - 2 * dpr);
      g.fillStyle = mid >= a && mid <= b ? inside : outside;
      g.fillRect(x, H - hs, w, hs);
    }
    // Shade what the bounds cut off.
    g.fillStyle = "#000000a0";
    if (a > 0) g.fillRect(0, 0, a, H);
    if (b < W) g.fillRect(b, 0, W - b, H);
    for (const [x, on] of [[a, lo != null], [b, hi != null]]) {
      g.strokeStyle = on ? "#fff" : "#ffffff55";
      g.lineWidth = 2 * dpr;
      g.beginPath();
      const px = Math.min(W - dpr, Math.max(dpr, x));
      g.moveTo(px, 0);
      g.lineTo(px, H);
      g.stroke();
    }
  }

  return { draw };
}
