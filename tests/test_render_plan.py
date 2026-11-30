"""render.reader_plan / FrameReader.map_rect / _composite: the export's pre-crop fast path."""

import numpy as np
import pytest
from PIL import Image

from server import crop, media, render

SRC = {"kind": "video", "width": 3840, "height": 2160}
OUT = (1080, 1920)
ASPECT = 9 / 16
FPS = 30


class _Mapper:
    """FrameReader's map_rect without starting ffmpeg."""

    def __init__(self, box, size):
        self.box = box
        self.w, self.h = size

    map_rect = media.FrameReader.map_rect


def _rects(keys, t0, dur):
    n = int(round(dur * FPS))
    return [crop.crop_at(keys, t0 + k / FPS, SRC["width"], SRC["height"], ASPECT) for k in range(n)]


@pytest.mark.parametrize("keys", [
    [],
    [{"t": 0, "cx": 0.2, "cy": 0.5, "h": 0.7}],
    [{"t": 0, "cx": 0.2, "cy": 0.5, "h": 0.7}, {"t": 2, "cx": 0.2, "cy": 0.5, "h": 0.7}],
])
def test_static_crop_arrives_at_output_size(keys):
    box, size, static = render.reader_plan(keys, SRC, 0.0, 3.0, FPS, ASPECT, OUT)
    assert static and size == OUT
    # The box is the crop to within half a source pixel on every edge.
    x, y, w, h = _rects(keys, 0.0, 3.0)[0]
    bx, by, bw, bh = box
    assert max(abs(bx - x), abs(by - y), abs(bx + bw - x - w), abs(by + bh - y - h)) <= 1.0


@pytest.mark.parametrize("t0", [0.0, 1.37])
def test_animated_crop_box_covers_every_rect(t0):
    keys = [{"t": 0, "cx": 0.0, "cy": 0.5, "h": 1.0}, {"t": 4, "cx": 1.0, "cy": 0.4, "h": 0.4}]
    dur = 4.0 - t0
    box, size, static = render.reader_plan(keys, SRC, t0, dur, FPS, ASPECT, OUT)
    assert not static
    m = _Mapper(box, size)
    source_rects = _rects(keys, t0, dur)
    mapped = [m.map_rect(*r) for r in source_rects]
    eps = 1e-6
    for x, y, w, h in mapped:
        assert x >= -eps and y >= -eps
        assert x + w <= size[0] + eps and y + h <= size[1] + eps
    # The tightest rect keeps as many rows as it had in the source, up to the
    # output's height: pre-scaling never costs detail the output could show.
    assert min(r[3] for r in mapped) >= min(OUT[1], min(r[3] for r in source_rects)) - 1


def test_downscales_when_every_rect_is_taller_than_the_output():
    keys = [{"t": 0, "cx": 0.3, "cy": 0.5, "h": 1.0}, {"t": 2, "cx": 0.7, "cy": 0.5, "h": 1.0}]
    box, size, static = render.reader_plan(keys, SRC, 0.0, 2.0, FPS, ASPECT, (540, 960))
    assert not static and size[1] == 960 and size[0] < box[2]


def test_pan_touching_edges_stays_inside():
    # The integration test's pan: cx 0 → 1 at full height, small source.
    src = {"kind": "video", "width": 320, "height": 240}
    keys = [{"t": 0, "cx": 0, "cy": 0.5, "h": 1}, {"t": 3, "cx": 1, "cy": 0.5, "h": 1}]
    box, size, _ = render.reader_plan(keys, src, 0.0, 3.0, 24, ASPECT, (180, 320))
    m = _Mapper(box, size)
    for k in range(72):
        x, y, w, h = m.map_rect(*crop.crop_at(keys, k / 24, 320, 240, ASPECT))
        assert x >= -1e-6 and x + w <= size[0] + 1e-6


def _gradient(w, h):
    xs = np.linspace(0, 255, w, dtype=np.float32)
    ys = np.linspace(0, 255, h, dtype=np.float32)
    r = np.broadcast_to(xs, (h, w))
    g = np.broadcast_to(ys[:, None], (h, w))
    b = (r + g) / 2
    return np.stack([r, g, b], -1).astype(np.uint8)


def _old_composite(layers, frames, rects, size):
    """The pre-fast-path implementation, kept as the reference."""
    out = None
    for layer, frame, (x, y, w, h) in zip(layers, frames, rects):
        img = Image.fromarray(frame).resize(size, Image.Resampling.BICUBIC, box=(x, y, x + w, y + h))
        arr = np.asarray(img, dtype=np.float32)
        out = arr * layer.weight if out is None else out + arr * layer.weight
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def test_precropped_composite_matches_full_frame_reference():
    src = {"kind": "image", "width": 640, "height": 360}
    full = _gradient(640, 360)
    out = (90, 160)
    keys = [{"t": 0, "cx": 0.3, "cy": 0.5, "h": 0.9}, {"t": 2, "cx": 0.7, "cy": 0.5, "h": 0.5}]
    box, size, _ = render.reader_plan(keys, src, 0.0, 2.0, 10, ASPECT, out)
    bx, by, bw, bh = box
    pre = np.asarray(Image.fromarray(full).resize(size, Image.Resampling.BICUBIC,
                                                  box=(bx, by, bx + bw, by + bh)))
    m = _Mapper(box, size)
    for t in (0.0, 0.7, 1.9):
        rect = crop.crop_at(keys, t, 640, 360, ASPECT)
        layers = [render.timing.Layer(0, t, 0.6), render.timing.Layer(1, t, 0.4)]
        new = np.frombuffer(render._composite(layers, [pre, pre], [m.map_rect(*rect)] * 2, out),
                            np.uint8).reshape(out[1], out[0], 3)
        ref = _old_composite(layers, [full, full], [rect] * 2, out)
        assert np.abs(new.astype(int) - ref.astype(int)).mean() < 2


def test_single_static_layer_is_passthrough():
    frame = _gradient(180, 320)
    layers = [render.timing.Layer(0, 0.0, 1.0)]
    assert render._composite(layers, [frame], [(0.2, 0.0, 180, 320)], (180, 320)) == frame.tobytes()
