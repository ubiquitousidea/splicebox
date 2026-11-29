"""Export a timeline to an H.264/AAC mp4.

The video pass composites frames in Python. A crop rect that moves and zooms
every frame isn't practical to express in an ffmpeg filter graph, and doing it
here means the export uses the same `timing` and `crop` code the preview
mirrors. Each active item has an ffmpeg decoder piping raw RGB frames in. Each
output frame is the crop of each layer, resized to the output size and blended
by the layers' weights. The result is piped to an ffmpeg encoder.

The audio pass happens first, as one ffmpeg filter graph that trims each
item's audio (silence for images and silent videos) and joins the pieces with
`acrossfade` where there is a transition and `concat` where there is a cut.
`acrossfade` overlaps its inputs by exactly `d` seconds, the same overlap rule
`timing.starts` uses, so audio and video stay in step.
"""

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


def _composite(layers, frames, rects, size) -> np.ndarray:
    out = None
    for layer, frame, (x, y, w, h) in zip(layers, frames, rects):
        img = Image.fromarray(frame).resize(size, Image.Resampling.BICUBIC, box=(x, y, x + w, y + h))
        arr = np.asarray(img, dtype=np.float32)
        out = arr * layer.weight if out is None else out + arr * layer.weight
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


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
                            readers[layer.index] = media.FrameReader(
                                src, it["in_t"] + layer.local_t,
                                timing.item_duration(it) - layer.local_t, fps)
                        rd = readers[layer.index]
                        frames.append(rd.read())
                        rects.append(crop.crop_at(it["crop_keys"], layer.local_t, rd.w, rd.h, aspect))
                    try:
                        enc.stdin.write(_composite(layers, frames, rects, (W, H)).tobytes())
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
