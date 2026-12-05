# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

splicebox is a browser-based video editor. A FastAPI back end (`server/`) does storage, media processing, CLIP embedding and export. A vanilla-JS front end (`web/`) has no build step and is served as static files by the same app. See README.md for the feature tour and keyboard shortcuts.

## Commands

```sh
brew install ffmpeg                                   # required: ffmpeg + ffprobe do all decoding/encoding
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # Python 3.13 (.tool-versions)
.venv/bin/uvicorn server.main:app --reload --port 8765               # app at http://localhost:8765

.venv/bin/pytest                                      # all tests
.venv/bin/pytest tests/test_timing.py                 # one file
.venv/bin/pytest tests/test_crop.py -k "midway"       # one case (crop cases are named by fixture "note")
.venv/bin/pytest -m "not slow"                        # skip the CLIP-model test
```

There is no linter, formatter or JS build configured.

Some tests skip themselves when a dependency is missing. Integration tests need `ffmpeg`. The JS checks in `test_crop.py` and `test_motion.py` need `node`. `test_embed.py` (marked `slow`) needs `data/models/clip_vit_b32_vision.onnx`. `tests/conftest.py` points `SPLICEBOX_DATA` at a temp dir before `server.db` is imported, so tests never touch the real `data/`. Without the model on disk it also points `SPLICEBOX_CLIP_MODEL` at a missing path, so tests never trigger the ~350 MB download.

## Architecture

**Data model** (`server/db.py`): source → clip → timeline item → crop keys. A *clip* is only a reference `(source_id, in_t, out_t)`; no media is cut. Crop keys belong to the timeline item, not the clip, because the crop's aspect ratio comes from the timeline. All file paths in the DB are relative to `DATA_DIR` (`SPLICEBOX_DATA`, default `data/`). `DATA_DIR` is read once at import. Each call opens a short-lived connection, and rows come back as dicts. The schema runs idempotently at startup; there are no migrations. A column added to an existing table also goes in `_ADDED_COLUMNS`, which `init()` applies with `ALTER TABLE` when the column is missing (additive changes only).

`sources.captured_at` comes from metadata (`media._capture_time` / `_exif_time`). `''` means probed and nothing found; `NULL` means not probed yet, and those rows are backfilled on a thread at startup. **Tags** live in `tags`, `source_tags` and `clip_tags`. Names are normalized by `db.normalize_tags`, and orphan tags are pruned on every write or delete. A source's effective tags are its own plus its clips' tags (`tags_for_sources` returns the latter as `clip_tags`). Clips don't inherit from sources.

**Review** (the "Filter clips" view, internally `map`): `clips.review` is `NULL` (unreviewed), `'kept'` or `'rejected'`, with an optional `reject_reason` (free text, normalized like tags). `reviewed_at` is set only on the first review and orders the map's ←/→ history. `reject_reasons` holds the reasons bound to keys 1–9 (at most 9). `init()` seeds the defaults only when it creates that table, so deleted defaults stay deleted. Rejection only affects the map; other views ignore it. `POST /api/clips/{id}/split` shrinks a video clip to `[in, t]` and creates `[t, out]` with the same tags. Both halves come back unreviewed. The map places the new half next to the old sprite and doesn't reload, because neither half has a vector yet. The map's filter (length in frames, source `file_size`, tag, review state) runs only in `map3d.js` (`passes`): it hides sprites, and → / ← skip hidden ones. `sources.file_size` is set at upload and backfilled at startup (`media.backfill_file_sizes`); clip rows carry it as `source_size`.

**Python and JS must stay in sync.** The browser preview and the export each compute the frame themselves, so these modules are paired:
- `server/timing.py` ↔ `web/timing.js`: item start times and which ≤2 layers are visible at time `t`. A cross-fade *overlaps* an item with the previous one, so each transition makes the movie shorter. The server sends each item's `start`, `duration` and clamped `xfade_in`, so the JS only mirrors `active()`.
- `server/crop.py` ↔ `web/crop.js`: crop keys are `{t, cx, cy, h}` as fractions of the source. Width is never stored because the timeline's aspect ratio fixes it. `tests/crop_fixture.json` holds the shared cases, and `test_crop.py` checks both implementations against it. If you change crop behaviour, update both files and the fixture's `expected` values.

**Server-side normalization.** `timing.clamp_xfades` limits cross-fade lengths every time items are stored (`_store_items`) and every time a timeline is returned (`_timeline_out`). Front-end code should treat the returned timeline as the truth and not trust its own values. `PUT /api/timelines/{id}/items` replaces the whole list (`db.replace_items`). An entry that carries an existing item `id` keeps that row and its crop keys; any entry without an `id` becomes a new row.

**Media** (`server/media.py`): everything goes through the ffmpeg/ffprobe binaries, except still images, which PIL reads. `probe` reports the *displayed* (rotated) dimensions. Frame grabs pipe BMP, not PNG: PNG-encoding a 4K frame costs ~1.4 s, and both are lossless, so embeddings are unchanged. Filmstrips take one input seek per tile on a shared thread pool. Never build them with an `fps`/`tile` pass, which decodes the whole file (50 s for an 11-minute 4K source). Videos the browser can't play get an H.264 proxy from a one-worker thread pool. Proxies are for playback only: export always reads the original. Images become 4 s clips.

**Background work** runs on plain threads; there is no task queue.
- Proxies: if a source is still `proxy_state = 'pending'` at startup, it is re-queued.
- Exports (`jobs.py` → `render.py`): one thread per export, with progress written to the `exports` table so a client polling after a restart still gets an answer. At startup, any export still marked `running` is set to `error`.
- Embedding (`embed_job.py`): one pass over the whole library, idempotent, and only a cache warmer. `GET /api/clips/map` starts the job when clips are missing vectors and reports them as `pending`; the page polls. Changing a clip's in or out point sets its embedding to NULL and restarts the job.
- Motion (`motion.py`): a one-worker pool, with job state only in memory; results land in the `motion` table. See **Motion** below.

**Export** (`render.py`): audio is rendered first, as one ffmpeg filter graph (`acrossfade` at transitions, `concat` at cuts). Video is composited frame by frame in Python. Each visible layer gets its own ffmpeg decoder piping raw RGB. `reader_plan` makes that decoder crop and scale first: a static crop arrives at exactly output size and passes straight through, while a moving crop arrives as the rects' bounding box, scaled so the tightest rect keeps ≥ output rows. `FrameReader.map_rect` maps source-pixel crop rects into the reader's pixels. Cross-fades blend with `Image.blend`. It uses the same `timing`/`crop` code as the preview mirrors. The export is authoritative; `web/preview.js` is a best-effort canvas monitor.

**Filter clips** (clip map, `map3d.js`): each clip is embedded by averaging CLIP ViT-B/32 (ONNX via onnxruntime) vectors from 8 sampled frames, then L2-normalizing. "Nearest text" (`labels.py`, `GET /api/clips/{id}/labels`) ranks the stock phrases in `server/label_vectors.npz` by cosine against the clip's vector. The npz is copied from picky, built there by `tools/build_label_vectors.py` with the text tower of the same checkpoint. Regenerate it there if the vision model ever changes, since the two towers must share a space. The 3D layout comes from t-SNE (default) or PCA. `projection.projected` caches the layout in SQLite, keyed on a hash of its exact input (method, ids, vector bytes, `_VERSION`), so nothing needs explicit invalidation. Bump `_VERSION` when the projection algorithm changes. `embed.py`'s docstring explains the CLIP normalization details; they are easy to get wrong. The CLIP and t-SNE code is adapted from a sibling project called `picky`.

**Motion** (`motion.py`, `/api/sources/{id}/motion`): one ffmpeg pass per (source, stride). The `fps=` filter matches `FrameReader`, so sample k sits at k·stride/fps. `select` keeps only frame pairs (k·N−1, k·N), and each value is the mean |Δ| of a 160 px gray frame against the frame *just before it*. Stride therefore only thins the grid; values at N match every Nth value at N=1 (`test_stride_only_thins_the_grid`). Decode still reads every frame, so it runs on a one-worker pool. Results are cached in the `motion` table (cascades with the source; bump `_VERSION` when the measure changes). In-flight job state lives only in memory, so a restart reads as `none`. Turning the series into clips (`segments`, plus the default threshold `otsu`, which runs on log values so cut spikes don't dominate) lives only in `web/motion.js`, with no Python twin. The clipper creates the clips through plain `POST /api/clips`.

**Front end**: ES modules with no bundler. three.js is loaded from jsdelivr through the import map in `web/index.html`. `app.js` switches between views (`library`, `clipper`, `map`, `timeline`). Each view module exports some of `init`, `show`, `hide` and `onKey`. `app.js` sends keydown to the active view's `onKey`, except while the user is typing (`state.isTyping`) or holding a modifier. `state.js` holds shared state and a small `EventTarget` bus (`timelines`, `timeline`, `clips`, `sources`, `view`, `tags`). `tags.js` is the chip editor used by the library, clipper and map. Tag saves emit only `tags`, never `clips`, because rebuilding the list under the input would steal its focus. `api.js` wraps fetch and throws Errors carrying the server's `detail` message, which unhandled rejections show as toasts.
