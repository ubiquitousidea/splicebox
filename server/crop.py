"""The crop frame of a timeline item as a function of time.

A key is `{t, cx, cy, h}`. `t` is seconds into the item. `cx` and `cy` are the
rect's centre as fractions of the source width and height. `h` is the rect's
height as a fraction of the source height. The width isn't stored: it is
fixed by the timeline's aspect ratio, so a key can't describe a frame of the
wrong shape.

The keys are linearly interpolated, and the first and last keys are held
outside their range. With no keys, the crop is the largest centred rect of the
right shape. web/crop.js mirrors this module; tests/test_crop.py checks both
against the same fixture.
"""

MIN_H = 0.02


def max_h(src_w: float, src_h: float, aspect: float) -> float:
    """The tallest rect at `aspect` that fits in the source, as a fraction of its height."""
    return min(1.0, src_w / (aspect * src_h))


def default_key(src_w: float, src_h: float, aspect: float) -> dict:
    return {"t": 0.0, "cx": 0.5, "cy": 0.5, "h": max_h(src_w, src_h, aspect)}


def interpolate(keys: list[dict], t: float, src_w: float, src_h: float, aspect: float) -> dict:
    if not keys:
        return default_key(src_w, src_h, aspect)
    keys = sorted(keys, key=lambda k: k["t"])
    if t <= keys[0]["t"]:
        return dict(keys[0])
    if t >= keys[-1]["t"]:
        return dict(keys[-1])
    for a, b in zip(keys, keys[1:]):
        if a["t"] <= t <= b["t"]:
            span = b["t"] - a["t"]
            u = (t - a["t"]) / span if span > 0 else 1.0
            return {
                "t": t,
                "cx": a["cx"] + (b["cx"] - a["cx"]) * u,
                "cy": a["cy"] + (b["cy"] - a["cy"]) * u,
                "h": a["h"] + (b["h"] - a["h"]) * u,
            }
    return dict(keys[-1])  # unreachable with sorted keys


def rect_px(key: dict, src_w: float, src_h: float, aspect: float) -> tuple[float, float, float, float]:
    """`(x, y, w, h)` in source pixels, clamped to lie inside the source."""
    hf = min(max(key["h"], MIN_H), max_h(src_w, src_h, aspect))
    h = hf * src_h
    w = h * aspect
    x = min(max(key["cx"] * src_w - w / 2, 0.0), src_w - w)
    y = min(max(key["cy"] * src_h - h / 2, 0.0), src_h - h)
    return x, y, w, h


def crop_at(keys: list[dict], t: float, src_w: float, src_h: float, aspect: float):
    return rect_px(interpolate(keys, t, src_w, src_h, aspect), src_w, src_h, aspect)
