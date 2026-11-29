// Mirror of server/crop.py. The preview and crop editor use this, and the
// export uses the Python version, so tests/test_crop.py runs both against
// tests/crop_fixture.json. Change both together.

export const MIN_H = 0.02;

export function maxH(srcW, srcH, aspect) {
  return Math.min(1, srcW / (aspect * srcH));
}

export function defaultKey(srcW, srcH, aspect) {
  return { t: 0, cx: 0.5, cy: 0.5, h: maxH(srcW, srcH, aspect) };
}

export function interpolate(keys, t, srcW, srcH, aspect) {
  if (!keys || keys.length === 0) return defaultKey(srcW, srcH, aspect);
  const ks = [...keys].sort((a, b) => a.t - b.t);
  if (t <= ks[0].t) return { ...ks[0] };
  const last = ks[ks.length - 1];
  if (t >= last.t) return { ...last };
  for (let i = 0; i < ks.length - 1; i++) {
    const a = ks[i], b = ks[i + 1];
    if (a.t <= t && t <= b.t) {
      const span = b.t - a.t;
      const u = span > 0 ? (t - a.t) / span : 1;
      return {
        t,
        cx: a.cx + (b.cx - a.cx) * u,
        cy: a.cy + (b.cy - a.cy) * u,
        h: a.h + (b.h - a.h) * u,
      };
    }
  }
  return { ...last };
}

// [x, y, w, h] in source pixels, clamped to lie inside the source.
export function rectPx(key, srcW, srcH, aspect) {
  const hf = Math.min(Math.max(key.h, MIN_H), maxH(srcW, srcH, aspect));
  const h = hf * srcH;
  const w = h * aspect;
  const x = Math.min(Math.max(key.cx * srcW - w / 2, 0), srcW - w);
  const y = Math.min(Math.max(key.cy * srcH - h / 2, 0), srcH - h);
  return [x, y, w, h];
}

export function cropAt(keys, t, srcW, srcH, aspect) {
  return rectPx(interpolate(keys, t, srcW, srcH, aspect), srcW, srcH, aspect);
}
