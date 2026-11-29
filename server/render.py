"""Export a timeline to an H.264/AAC mp4.

The video pass composites frames in Python. A crop rect that moves and zooms
every frame isn't practical to express in an ffmpeg filter graph, and doing it
here means the export uses the same `timing` and `crop` code the preview
mirrors. Each active item has an ffmpeg decoder piping raw RGB frames in. Each
output frame is the crop of each layer, resized to the output size and blended
by the layers' weights. The result is piped to an ffmpeg encoder.

Python only touches as many pixels as it must. Before an item's decoder
starts, `reader_plan` works out the region its crop will ever cover, and
ffmpeg crops and scales to that region before piping. For a static crop (no
keys, or one), that region is the crop itself at output size, so the frame
reaches the encoder untouched. The integer crop box puts the frame at most
half a source pixel from the fractional rect the preview draws. For a
moving or zooming crop, the region is the rects' bounding box, scaled so that
the tightest rect still has at least the output's height in rows. Each frame
is then resized here from that smaller frame instead of from the full source.

The audio pass happens first, as one ffmpeg filter graph that trims each
item's audio (silence for images and silent videos) and joins the pieces with
`acrossfade` where there is a transition and `concat` where there is a cut.
`acrossfade` overlaps its inputs by exactly `d` seconds, the same overlap rule
`timing.starts` uses, so audio and video stay in step.
"""

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from . import crop, db, media, timing

SAMPLE_RATE = 48000


def output_size(tl: dict) -> tuple[int, int]:
    h = int(tl["height"]) // 2 * 2
    w = round(h * tl["aspect_w"] / tl["aspect_h"] / 2) * 2
    return max(2, w), max(2, h)


def prepare(timeline_id: int) -> tuple[dict, list[dict], dict[int, dict]]:
    tl = db.get_timeline(timeline_id)
    if tl is None:
        raise LookupError(f"timeline {timeline_id} not found")
    items = db.get_items(timeline_id)
    if not items:
        raise ValueError("timeline is empty")
    for it, x in zip(items, timing.clamp_xfades(items, tl["fps"])):
        it["xfade_in"] = x
    sources = {it["source_id"]: db.get_source(it["source_id"]) for it in items}
    return tl, items, sources


def build_audio(items: list[dict], sources: dict[int, dict], dest: Path) -> None:
    args: list[str] = ["ffmpeg", "-y", "-v", "error"]
    graph: list[str] = []
    n_inputs = 0
    fmt = f"aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo"
    for i, it in enumerate(items):
        src = sources[it["source_id"]]
        dur = timing.item_duration(it)
        if src["kind"] == "video" and src["has_audio"]:
            args += ["-ss", f"{it['in_t']:.4f}", "-t", f"{dur:.4f}",
                     "-i", str(media.abs_path(src["path"]))]
            # apad + atrim pins the length exactly, even if the stream is a hair short.
            graph.append(f"[{n_inputs}:a:0]{fmt},apad,atrim=0:{dur:.4f},asetpts=N/SR/TB[a{i}]")
            n_inputs += 1
        else:
            graph.append(f"anullsrc=r={SAMPLE_RATE}:cl=stereo,{fmt},atrim=0:{dur:.4f},"
                         f"asetpts=N/SR/TB[a{i}]")
    cur = "a0"
    for i in range(1, len(items)):
        x = float(items[i]["xfade_in"])
        if x > 0:
            graph.append(f"[{cur}][a{i}]acrossfade=d={x:.4f}:c1=tri:c2=tri[m{i}]")
        else:
            graph.append(f"[{cur}][a{i}]concat=n=2:v=0:a=1[m{i}]")
        cur = f"m{i}"
    args += ["-filter_complex", ";".join(graph), "-map", f"[{cur}]",
             "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE), str(dest)]
    media._run(args)


def reader_plan(keys: list[dict], src: dict, local_t0: float, dur: float, fps: float,
                aspect: float, out_size: tuple[int, int]):
    """`(box, size, static)` for an item's FrameReader: what to crop to and scale to.

    `box` is `(x, y, w, h)` in source pixels and covers the crop rect at every
    output frame the reader will serve, from `local_t0` for `dur` seconds.
    `static` means the crop never moves, so the box *is* the crop (rounded to
    whole pixels) and the reader's frames are the output frames.
    """
    W, H = out_size
    sw, sh = src["width"], src["height"]
    n = max(1, math.ceil(dur * fps - 1e-6))
    rects = [crop.crop_at(keys, local_t0 + k / fps, sw, sh, aspect) for k in range(n)]
    first = rects[0]
    if all(max(abs(a - b) for a, b in zip(r, first)) < 1e-6 for r in rects):
        x, y, w, h = first
        bw, bh = max(1, round(w)), max(1, round(h))
        bx = min(max(0, round(x)), sw - bw)
        by = min(max(0, round(y)), sh - bh)
        return (bx, by, bw, bh), (W, H), True
    x0 = max(0, math.floor(min(r[0] for r in rects)) - 1)
    y0 = max(0, math.floor(min(r[1] for r in rects)) - 1)
    x1 = min(sw, math.ceil(max(r[0] + r[2] for r in rects)) + 1)
    y1 = min(sh, math.ceil(max(r[1] + r[3] for r in rects)) + 1)
    bw, bh = x1 - x0, y1 - y0
    s = min(1.0, H / min(r[3] for r in rects))
    return (x0, y0, bw, bh), (max(1, round(bw * s)), max(1, round(bh * s))), False


def _fit(frame: np.ndarray, rect, size) -> Image.Image:
    """`frame`'s `rect` at `size`, skipping the resize when it already is that."""
    x, y, w, h = rect
    fh, fw = frame.shape[:2]
    img = Image.fromarray(frame)
    if (fw, fh) == size and max(abs(x), abs(y), abs(w - fw), abs(h - fh)) < 0.5:
        return img
    # Mapping into the reader's pixels can overshoot an edge by float slop,
    # and PIL rejects a box even a hair outside the image.
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(fw), x + w), min(float(fh), y + h)
    return img.resize(size, Image.Resampling.BICUBIC, box=(x0, y0, x1, y1))


def _composite(layers, frames, rects, size) -> bytes:
    """The output frame as rgb24 bytes: one layer as is, two cross-faded."""
    if len(layers) == 1:
        x, y, w, h = rects[0]
        fh, fw = frames[0].shape[:2]
        if (fw, fh) == size and max(abs(x), abs(y), abs(w - fw), abs(h - fh)) < 0.5:
            return frames[0].tobytes()
        return _fit(frames[0], rects[0], size).tobytes()
    back, front = (_fit(f, r, size) for f, r in zip(frames, rects))
    # Image.blend is back·(1−a) + front·a in C; the weights already sum to 1.
    return Image.blend(back, front, float(layers[1].weight)).tobytes()


def render(timeline_id: int, dest: Path, on_progress=None) -> Path:
    tl, items, sources = prepare(timeline_id)
    fps = float(tl["fps"])
    W, H = output_size(tl)
    aspect = tl["aspect_w"] / tl["aspect_h"]
    item_starts, total = timing.starts(items)
    n_frames = max(1, round(total * fps))

    work = dest.parent / f".work_{dest.stem}"
    work.mkdir(parents=True, exist_ok=True)
    try:
        audio = work / "audio.wav"
        build_audio(items, sources, audio)

        tmp_out = work / "out.mp4"
        with open(work / "encoder.log", "wb") as log:
            enc = subprocess.Popen(
                ["ffmpeg", "-y", "-v", "error",
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-",
                 "-i", str(audio), "-map", "0:v", "-map", "1:a",
                 "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                 "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(tmp_out)],
                stdin=subprocess.PIPE, stderr=log,
            )
            readers: dict[int, media.FrameReader] = {}
            try:
                for f in range(n_frames):
                    t = f / fps
                    layers = timing.active(items, item_starts, t)
                    if not layers:  # float slop at the very end
                        layers = [timing.Layer(len(items) - 1,
                                               timing.item_duration(items[-1]) - 1 / fps, 1.0)]
                    # Close decoders whose items have finished.
                    live = {l.index for l in layers}
                    for idx in [k for k in readers if k not in live and k < min(live)]:
                        readers.pop(idx).close()
                    frames, rects = [], []
                    for layer in layers:
                        it = items[layer.index]
                        src = sources[it["source_id"]]
                        if layer.index not in readers:
                            # Start the decoder at this item's local time so its
                            # frame grid lines up with the output's.
                            remaining = timing.item_duration(it) - layer.local_t
                            box, size, static = reader_plan(it["crop_keys"], src, layer.local_t,
                                                            remaining, fps, aspect, (W, H))
                            rd = media.FrameReader(
                                src, it["in_t"] + layer.local_t, remaining, fps, box, size)
                            rd.static = static
                            readers[layer.index] = rd
                        rd = readers[layer.index]
                        frames.append(rd.read())
                        if rd.static:
                            rects.append((0.0, 0.0, rd.w, rd.h))
                        else:
                            rect = crop.crop_at(it["crop_keys"], layer.local_t,
                                                src["width"], src["height"], aspect)
                            rects.append(rd.map_rect(*rect))
                    try:
                        enc.stdin.write(_composite(layers, frames, rects, (W, H)))
                    except BrokenPipeError:
                        break
                    if on_progress and (f % 10 == 0 or f == n_frames - 1):
                        on_progress(f + 1, n_frames)
            finally:
                for rd in readers.values():
                    rd.close()
                try:
                    enc.stdin.close()
                except BrokenPipeError:
                    pass
                code = enc.wait()
        if code != 0:
            tail = (work / "encoder.log").read_text(errors="replace").strip().splitlines()[-3:]
            raise media.MediaError(f"encoder failed: {' | '.join(tail)}")
        tmp_out.replace(dest)
        return dest
    finally:
        shutil.rmtree(work, ignore_errors=True)
