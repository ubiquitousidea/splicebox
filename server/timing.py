"""Where each timeline item sits in output time, and what is visible at time t.

Items are laid end to end, and a cross-fade *overlaps* an item with its
predecessor by `xfade_in` seconds, so the movie gets shorter by the length of
every transition:

    start[0] = 0
    start[i] = start[i-1] + dur[i-1] - xfade_in[i]
    total    = start[-1] + dur[-1]

web/timing.js mirrors this file line for line; the preview and the export must
agree about which frame is on screen, so change both together.
"""

from dataclasses import dataclass
from datetime import datetime


def item_duration(item: dict) -> float:
    return float(item["out_t"]) - float(item["in_t"])


def clamp_xfades(items: list[dict], fps: float) -> list[float]:
    """Legal cross-fade lengths for `items`, in order.

    A fade can't be longer than either clip it joins. Also, an item's
    incoming and outgoing fades together must leave at least a frame of it
    unfaded, so no more than two items are ever on screen at once.
    """
    frame = 1.0 / fps
    out: list[float] = []
    for i, it in enumerate(items):
        if i == 0:
            out.append(0.0)
            continue
        prev_dur = item_duration(items[i - 1])
        cap = min(prev_dur - out[i - 1], item_duration(it)) - frame
        out.append(round(max(0.0, min(float(it.get("xfade_in") or 0.0), cap)), 4))
    return out


def chrono_key(clip: dict) -> tuple:
    """Sort key putting clips in the order they were filmed.

    A clip's moment is its source's capture time plus its in point, so clips
    from two cameras at one event interleave. A naive capture time counts as
    local time, as `Date.parse` reads it in the library. Clips whose source
    has no usable capture date go last, by source and then in point.
    """
    in_t = float(clip["in_t"])
    try:
        at = datetime.fromisoformat(clip.get("captured_at") or "").timestamp()
    except (TypeError, ValueError, OverflowError, OSError):
        return (1, 0.0, clip["source_id"], in_t)
    return (0, at + in_t, clip["source_id"], in_t)


def starts(items: list[dict]) -> tuple[list[float], float]:
    """Each item's start in output seconds, and the total running time."""
    result: list[float] = []
    t = 0.0
    for i, it in enumerate(items):
        if i > 0:
            t = result[-1] + item_duration(items[i - 1]) - float(it["xfade_in"])
        result.append(t)
    total = result[-1] + item_duration(items[-1]) if items else 0.0
    return result, total


@dataclass
class Layer:
    index: int      # position in the items list
    local_t: float  # seconds into the item
    weight: float   # 1 = fully opaque


def active(items: list[dict], item_starts: list[float], t: float) -> list[Layer]:
    """The items visible at output time `t`, back to front (≤ 2 of them).

    During a cross-fade both items are listed and their weights sum to 1;
    the incoming item's weight rises linearly across the overlap.
    """
    layers: list[Layer] = []
    for i, it in enumerate(items):
        s = item_starts[i]
        if s <= t < s + item_duration(it):
            layers.append(Layer(i, t - s, 1.0))
    if len(layers) == 2:
        back, front = layers
        fade = float(items[front.index]["xfade_in"])
        alpha = min(1.0, max(0.0, front.local_t / fade)) if fade > 0 else 1.0
        back.weight, front.weight = 1.0 - alpha, alpha
    return layers
