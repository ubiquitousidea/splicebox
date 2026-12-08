"""Local peaks in a motion series (see motion.py), as candidate key frames.

The slope of the series is estimated with a moving linear regression: fitting
a line by least squares to the 2m + 1 samples centred on i gives the slope

    slope[i] = Σ_j j · x[i + j] / Σ_j j²,      j = −m … m

which is a correlation with the weights w_j = j / S (S = Σ j²). Convolution
flips its kernel, so the kernel handed to `np.convolve` is those weights
reversed (−j / S). A peak is where that slope crosses zero going down.

The same regression's fitted value at the window centre is the window mean,
so the smoothed curve that prominence is measured on is a box filter of the
same width. Prominence is topographic (as in scipy.signal): from the peak,
walk each way until the curve rises above the peak again (or the series
ends); the higher of the two minima on those walks is the peak's base. A
wiggle on top of a big hump therefore doesn't hide the hump: its highest
point gets the hump's whole height.

Everything works on log(v + EPS), as `otsu` in web/motion.js does: a cut or a
flash scores 20x ordinary motion, and on a linear scale those few spikes would
be the only peaks with any prominence.

There is no JS twin: the Clipper asks the server for a preview.
"""

import bisect

import numpy as np

EPS = 1e-4


def half_width(window_s: float, step: float) -> int:
    """The regression half-width m, in samples, for a window of `window_s` seconds."""
    if not step > 0:
        return 1
    return max(1, round(window_s / step / 2))


def slope_kernel(m: int) -> np.ndarray:
    """Least-squares slope weights j / Σj² for j = −m … m, reversed for np.convolve."""
    j = np.arange(-m, m + 1, dtype=np.float64)
    w = j / float((j * j).sum())
    return w[::-1].copy()


def _padded(x: np.ndarray, m: int) -> np.ndarray:
    return np.pad(x, m, mode="edge")


def slope(x, m: int, step: float = 1.0) -> np.ndarray:
    """The moving-regression slope of `x` per unit time (one value per sample).

    The ends are edge-padded, so the first and last m values are biased toward
    zero; that only matters within m samples of either end.
    """
    x = np.asarray(x, dtype=np.float64)
    return np.convolve(_padded(x, m), slope_kernel(m), mode="valid") / step


def smooth(x, m: int) -> np.ndarray:
    """The moving-regression fit at each window's centre: the window mean."""
    x = np.asarray(x, dtype=np.float64)
    k = np.full(2 * m + 1, 1.0 / (2 * m + 1))
    return np.convolve(_padded(x, m), k, mode="valid")


def _left_higher(xs: np.ndarray) -> np.ndarray:
    """For each i, the last index j < i with xs[j] > xs[i], or -1 (monotonic stack)."""
    out = np.full(len(xs), -1, dtype=np.int64)
    stack: list[int] = []
    for i, v in enumerate(xs):
        while stack and xs[stack[-1]] <= v:
            stack.pop()
        out[i] = stack[-1] if stack else -1
        stack.append(i)
    return out


MAX_GAP = 2  # longest run of zero samples taken as missing, not as stillness


def fill_zeros(values) -> np.ndarray:
    """Short runs of zero samples interpolated from their neighbours.

    An isolated zero is not "no motion" but "no measurement": motion.py
    stores 0 for frame 0 (nothing before it), and a duplicated frame (frame-
    rate conversion, a dropped frame) also diffs to exactly 0. In log space
    either is a pit far below real stillness, and climbing out of it reads as
    a peak. Longer runs are kept: a static shot can decode to identical
    frames, and that stillness is real.
    """
    v = np.asarray(values, dtype=np.float64).copy()
    zero = ~(v > 0)
    if not zero.any() or zero.all():
        return v
    good = ~zero
    idx = np.arange(len(v))
    i = 0
    while i < len(v):
        if not zero[i]:
            i += 1
            continue
        j = i
        while j < len(v) and zero[j]:
            j += 1
        if j - i <= MAX_GAP:
            v[i:j] = np.interp(idx[i:j], idx[good], v[good])
        i = j
    return v


def analyze(values, step: float, window_s: float = 1.0) -> dict:
    """The log series, its smoothed curve and slope, and the slope's down-crossings."""
    v = fill_zeros(values)
    x = np.log(np.maximum(v, 0.0) + EPS)
    m = half_width(window_s, step)
    d = slope(x, m, step)
    xs = smooth(x, m)
    crossings = np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0)) if len(d) > 1 else np.array([], int)
    return {"m": m, "x": x, "xs": xs, "slope": d, "crossings": crossings}


def find_peaks(values, step: float, *, duration: float | None = None, window_s: float = 1.0,
               min_prominence: float = 0.4, min_gap_s: float = 2.0,
               max_len_s: float = 8.0) -> list[dict]:
    """Motion peaks of a series sampled every `step` seconds (sample k at k·step).

    Returns `[{t, score, hint_in, hint_out}]` sorted by t: `score` is the
    prominence in log units (0.7 ≈ twice the surrounding motion), and
    `hint_in`/`hint_out` bound where the smoothed motion is above halfway
    between the peak and its base, at most `max_len_s` long, at least the
    regression window, and inside [0, duration].
    """
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n < 3 or not step > 0:
        return []
    if duration is None:
        duration = n * step
    a = analyze(v, step, window_s)
    m, xs = a["m"], a["xs"]
    if not len(a["crossings"]):
        return []

    left_hi = _left_higher(xs)
    right_hi = len(xs) - 1 - _left_higher(xs[::-1])[::-1]  # first j > i with xs[j] > xs[i], or n

    candidates = []
    seen: set[int] = set()
    for c in a["crossings"]:
        # The smoothed top sits at the crossing; the frame is the rawest top near it.
        top = int(c if xs[c] >= xs[c + 1] else c + 1)
        if top in seen:
            continue
        seen.add(top)
        lo, hi = max(0, c - m), min(n, c + 2 + m)
        frame = lo + int(np.argmax(v[lo:hi]))
        lj, rj = int(left_hi[top]), int(right_hi[top])
        left_base = float(xs[lj + 1:top + 1].min()) if top > lj + 1 else float(xs[top])
        right_base = float(xs[top:rj].min()) if rj > top else float(xs[top])
        prominence = float(xs[top]) - max(left_base, right_base)
        if prominence < min_prominence or prominence <= 0:
            continue
        # Half-prominence width: walk out while the curve stays above the half line.
        half = float(xs[top]) - prominence / 2
        i0 = top
        while i0 > 0 and xs[i0 - 1] > half:
            i0 -= 1
        i1 = top
        while i1 < n - 1 and xs[i1 + 1] > half:
            i1 += 1
        candidates.append((prominence, frame, i0, i1))

    # Strongest first; anything within min_gap of a kept peak goes.
    candidates.sort(key=lambda p: (-p[0], p[1]))
    kept_t: list[float] = []
    out = []
    for prominence, frame, i0, i1 in candidates:
        t = float(min(frame * step, duration))
        k = bisect.bisect_left(kept_t, t)
        if (k < len(kept_t) and kept_t[k] - t < min_gap_s) or (k > 0 and t - kept_t[k - 1] < min_gap_s):
            continue
        kept_t.insert(k, t)
        out.append({"t": t, "score": prominence, **_hint(t, i0 * step, i1 * step,
                                                          window_s, max_len_s, duration)})
    out.sort(key=lambda p: p["t"])
    return out


def _hint(t: float, a: float, b: float, min_len: float, max_len: float,
          duration: float) -> dict:
    """[a, b] around t, grown to min_len, cut to max_len (keeping t inside), in [0, duration]."""
    a, b = min(a, t), max(b, t)
    if b - a < min_len:
        pad = (min_len - (b - a)) / 2
        a, b = a - pad, b + pad
    if b - a > max_len:
        # Cut the longer side first so the peak stays as central as it can.
        a = max(a, t - max_len / 2)
        b = min(b, a + max_len)
        a = max(a, b - max_len)
    a, b = max(0.0, a), min(duration, b)
    return {"hint_in": round(a, 4), "hint_out": round(b, 4)}
