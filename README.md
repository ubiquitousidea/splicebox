# splicebox

A browser-based video editor with a Python back end. Upload images and videos,
cut clips with the keyboard, explore your clips in a 3D map of their CLIP
embeddings, arrange them on a timeline with cross-fades and keyframed crops,
and export an mp4.

## Setup

```sh
brew install ffmpeg                 # ffmpeg + ffprobe do all decoding/encoding
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn server.main:app --reload --port 8765
```

Open http://localhost:8765.

The clip map needs the CLIP ViT-B/32 vision model (~350 MB, ONNX). It is
downloaded to `data/models/` the first time clips are embedded. To reuse a copy
you already have, put it at `data/models/clip_vit_b32_vision.onnx` or point
`SPLICEBOX_CLIP_MODEL` at it.

Everything the app stores is under `data/`: `splicebox.db` (SQLite),
`originals/`, `proxies/`, `cache/`, `models/`, `exports/`. Set `SPLICEBOX_DATA`
to keep it somewhere else.

## Using it

**Library.** Drop images or videos onto the page. Videos the browser can't
play natively (ProRes, HEVC in .mov, 10-bit, etc.) get an H.264 proxy for
playback, and exports always read the original. Each image becomes a 4-second
clip right away.

**Clipper.** Click a source to open it. Scrub on the thumbnail filmstrip.

| key | action |
| --- | --- |
| `i` | set the in point at the playhead |
| `o` | set the out point at the playhead |
| `e` | extract in→out as a clip (a missing mark means the start/end) |
| `space` | play / pause |
| `←` `→` | step one frame (`⇧` for one second) |
| `Esc` | clear marks |

Clips are stored as references (source, in, out), not as new video files.
Double-click a clip's name to rename it. `+TL` adds it to the active timeline.

**Clip map.** Each clip is embedded with CLIP by averaging the vectors of 8
frames sampled across it. Then t-SNE (or PCA) places the whole library in 3D.
Drag to orbit, scroll to zoom, click to preview, and double-click to add a clip
to the timeline.

**Timeline.** Each timeline has its own aspect ratio, height and frame rate.
- Drag nodes to reorder them.
- Click a `cut` pill to add a cross-fade. Drag it to change the length, and
  double-click it to go back to a cut.
- Click the ruler to move the playhead. `space` plays, `Delete` removes the
  selected node, and double-click (or `c`) opens the crop editor.

**Crop editor.** The frame is locked to the timeline's aspect ratio. Dragging
it, dragging a corner or scrolling keys it at the playhead. `k` keys the
current frame. Between keys the frame is interpolated linearly. Drag the
diamonds to retime keys, and press `Delete` to remove the selected one.

**Export** renders the timeline to H.264/AAC mp4 at the timeline's settings.
Cross-fades blend the audio as well as the picture.

## Layout

```
server/
  main.py        HTTP API + static files
  db.py          SQLite schema and queries
  media.py       ffprobe, proxies, frame grabs, filmstrips, raw frame decoding
  embed.py       CLIP embeddings (image and clip)   embed_job.py  background embedding
  projection.py  t-SNE / PCA to 3D, cached by input fingerprint
  timing.py      where items sit in time; what's visible at time t
  crop.py        crop keyframe interpolation
  render.py      export: Python-composited video + ffmpeg audio graph
  jobs.py        export jobs
web/             vanilla JS modules; three.js from a CDN for the map
  timing.js, crop.js mirror timing.py / crop.py (tests check crop against a shared fixture)
tests/           pytest; integration tests need ffmpeg, the embedding test needs the model
```

The CLIP and t-SNE code is adapted from the `picky` project.

## Tests

```sh
.venv/bin/pytest
```
