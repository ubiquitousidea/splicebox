# splicebox

A browser-based video editor with a Python back end. Upload images and videos,
cut clips with the keyboard, explore your clips in a 2D or 3D map of their CLIP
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

Filter clips needs the CLIP ViT-B/32 vision model (~350 MB, ONNX). It is
downloaded to `data/models/` the first time clips are embedded. To reuse a copy
you already have, put it at `data/models/clip_vit_b32_vision.onnx` or point
`SPLICEBOX_CLIP_MODEL` at it.

Object detection (optional, see **Key frames** below) needs Ultralytics:

```sh
.venv/bin/pip install -r requirements-detect.txt
```

That brings torch and coremltools, and pins `numpy<=2.3.5`, which Ultralytics'
CoreML export requires. The YOLO weights (`yolo11s.pt`, or whatever
`SPLICEBOX_YOLO_MODEL` names) download to `data/models/` on first use.

Everything the app stores is under `data/`: `splicebox.db` (SQLite),
`originals/`, `proxies/`, `cache/`, `models/`, `exports/`. Set `SPLICEBOX_DATA`
to keep it somewhere else.

## Using it

**Library.** Drop images or videos onto the page. Videos the browser can't
play natively (ProRes, HEVC in .mov, 10-bit, etc.) get an H.264 proxy for
playback, and exports always read the original. Each image becomes a 4-second
clip right away.

Sort the library by capture date (read from the file's metadata: QuickTime
`creationdate`/`creation_time`, or EXIF `DateTimeOriginal` for photos), file
name or import time, and flip the order with the arrow. Type keyword tags into a
card's `+ tag` box: Enter or comma adds a tag, Backspace in an empty box
removes the last one. A source also shows its clips' tags as dashed chips. The
Tag menu filters the library by a source's own tags plus its clips' tags.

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
Each clip row has its own tag box.

**Motion.** Under the filmstrip, pick how often to sample (every 1 to 30
frames) and press **Analyze motion**. At each sample, splicebox measures how
much the frame changed from the frame just before it. That is the mean absolute
difference of a small grayscale copy, from 0 to 1, so the values stay on one
scale whatever rate you pick. The curve appears under the filmstrip, with a
histogram of the values next to the controls. The threshold starts at an
automatic still/moving split. Drag it on the histogram, or drag the dashed line
on the curve. Blue bands show the stretches above the threshold. **Merge gaps
<** joins stretches that are close together, and **Min clip** drops short
spikes. **Extract N clips** turns each band into a clip. Results are cached per
source and rate, so reopening a source shows its curve right away.

**Key frames.** Motion clips cut by a threshold tend to be too long, too short
or dull. Key frames are single moments instead: you cull them on the map, then
cut a clip around the ones worth keeping. Once a source has been analyzed for
motion, the **Key frames** row under the motion controls previews motion
peaks on the curve and the filmstrip (blue) as you change the settings:

- **Window**: the slope of the motion curve comes from a moving linear
  regression over this many seconds (the curve convolved with the regression
  slope kernel, drawn faintly over the motion curve). A peak is where the slope
  crosses zero going down. A wider window gives fewer, broader peaks.
- **Prominence**: how far a peak has to rise above its surroundings, in log
  units (0.7 is about twice the motion).
- **Gap**: peaks closer together than this keep only the stronger one.
- **Clip ≤**: the longest suggested clip around a peak. The suggestion runs
  from where motion first rises halfway up the peak to where it falls back.

**Extract N frames** stores them. Running it again with other settings replaces
the unreviewed ones and keeps anything you've reviewed.

**Objects** runs YOLO with ByteTrack over the video, only when you press
**Detect objects**. A frame is flagged (green) where a new object appears:
the birth of a track that lasts at least **Track ≥** seconds. A track that
starts within a second after another of the same class was lost counts as the
same object picked up again. On Apple silicon the model is exported once to
CoreML and runs on the Neural Engine. On an M4 Pro that is about 150 frames/s,
against about 50 on MPS, and decoding is the bottleneck: about 12× real time
for 4K at the default 10 fps. Tracks are stored, so changing **Track ≥** later
doesn't re-run the model.

**Filter clips** has a **Clips | Frames** switch. In **Frames**, **Find
frames…** does all of this for every video at once (analyzing motion first
where needed). See **Reviewing frames** below.

**Filter clips.** This is a map of every clip. Each clip is embedded with CLIP by averaging the vectors of 8
frames sampled across it. Then t-SNE (or PCA) lays out the whole library, flat
(**2D**, the default) or in **3D**. In 2D, drag to pan and scroll to zoom; the
thumbnails keep their size on screen, so zooming in spreads a crowded group
apart. In 3D, drag to orbit around the middle of the layout. Click a clip to
preview it (the view stays where it is), and double-click to add it to the
timeline. Hover the **?** at the right of the toolbar for the mouse and
keyboard shortcuts. **Grid** shows the selected clip with its 8 nearest clips
by CLIP cosine around it; t-SNE / PCA are hidden there because they don't apply. The panel on the right is for the selected clip. It loops
there: `space` plays and pauses, `,` / `.` step one frame, `⇧,` / `⇧.` step one
second, and the bar under the video scrubs through the clip. You can tag it and
review it from the panel.

**Related clips** lists the n clips closest to the selected one by CLIP cosine
(the real embedding distance, not distance in the layout). On the map they get
a blue ring and a line from the selected clip, and with **Dim others** ticked
every other clip fades. Click a related clip to select it. Tick **Nearest
text** to list the n stock phrases closest to its CLIP vector, from a
~850-phrase vocabulary of scenes and subjects (`server/label_vectors.npz`, built
in `picky`). There is always a nearest phrase, so read the scores against each
other.

**Reviewing clips.** Click a clip, then press `→` to jump to the
nearest clip you haven't reviewed yet (nearest in the layout on screen, 2D or 3D). The clip you
leave is marked kept. Press `x` to reject the current clip, or `1`–`9` to
reject it with one of the numbered reasons listed under **Review** (out of
focus, motion blur and exposure problem to start with). Add your own with
**+ reason**, or click a reason to apply it. Press `x` on a rejected clip to
keep it after all. `←` steps back through the clips you've reviewed, in the
order you reviewed them, and `→` steps forward again. In 2D the map pans only
when the next clip would be near the edge. With **Review path** ticked (it
starts off), the map draws the route through the clips you've reviewed, in
review order (older steps fainter), and a dashed line to the clip `→` will go
to next. In
**Filters**, untick **rejected** (or kept, or unreviewed) to hide those clips
from the map without moving anything else.
If only part of a clip is worth keeping, move the playhead to where it
changes and press `s` (or click **Split at playhead**). The clip keeps the
part before the playhead, and a new clip with the same tags gets the rest,
placed right beside it. Both halves start unreviewed, so reject the half you
don't want. The halves move to their own places in the layout once they've
been embedded and the map reloads.
**Reset reviewed** makes kept clips unreviewed again; rejections stay. Review
state is saved, so you can pick up where you left off.

**Reviewing frames.** Switch the map to **Frames**. Every key frame is
embedded with CLIP on its own and laid out like the clips, and `→`, `←`, `x`
and `1`–`9` review frames just as they review clips. The side panel shows the
frame's video looping over the suggested range, with YOLO's boxes drawn on it
if the source has been searched for objects. Under it is a strip of frames
around the moment, with the motion curve, other key frames as ticks and
existing clips as orange bars.

| key | action |
| --- | --- |
| drag on the strip | move the nearer of in / out |
| `i` / `o` | in / out at the playhead |
| `Enter` | cut in→out as a clip, mark the frame kept, go to the next frame |
| `⇧Enter` | cut the clip and stay, to cut several around one frame |
| `-` / `=` | widen / narrow the strip (±2 to ±30 s) |
| `Esc` | back to the suggested range |
| `space`, `,` `.` | play, step |

The frame filter has prominence as a histogram, which detector found the
frame, the kind of object, review state, and **hide frames inside a clip**,
which hides moments you have already cut.

**Filtering clips.** **Filters** in the map's toolbar shows or hides the filter
bar above the map. Clip length (seconds) is a histogram on a log scale. Drag
its left or right handle to set the shortest or longest clip shown, or type
exact values under it. Drag a handle back to its end to remove that limit. Faint bars count every
clip; solid bars count the clips the *other* filters let through. You can also
show only clips with a given tag, or only the review states you tick. Hidden
clips stay where they are in the layout, and `→` / `←` skip them. Stills have
no real length, so the length filter lets them through. **Clear filters** shows
everything again. The filters, and whether the bar is open, are remembered
between visits.

**Building a timeline from clips.** **Build timeline** in the map's toolbar
makes a new timeline from the clips the filter shows (say, kept favorites),
in the order they were filmed, with a 0.5 s cross-fade at every join. Order
comes from each video's capture date plus the clip's in point, so clips from
two cameras at the same event interleave. Clips from videos with no capture
date go at the end. To use only some of the shown clips, `⌘`-click (or
Ctrl-click) them on the map or in the grid: picked clips get a green ring, and
the button switches to "from N picked". `Esc` or **×** clears the picks. The
new timeline opens in **Timeline**, and your other timelines are left alone.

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
  db.py          SQLite schema and queries (incl. tags)
  media.py       ffprobe, proxies, frame grabs, filmstrips, raw frame decoding
  embed.py       CLIP embeddings (image and clip)   embed_job.py  background embedding
  labels.py      nearest stock phrases to a clip's vector (label_vectors.npz)
  projection.py  t-SNE / PCA to 2D or 3D, cached by input fingerprint; nearest clips by cosine
  timing.py      where items sit in time; what's visible at time t
  crop.py        crop keyframe interpolation
  render.py      export: Python-composited video + ffmpeg audio graph
  jobs.py        export jobs
  motion.py      per-frame motion analysis jobs (cached in SQLite)
  peaks.py       motion peaks: moving-regression slope kernel, zero crossings, prominence
  frames.py      key-frame extraction (peaks, new objects) and the library-wide job
  detect.py      optional YOLO + ByteTrack (CoreML / MPS / CPU), births of new objects
web/             vanilla JS modules; three.js from a CDN for the map
  tags.js        the tag chip editor shared by library, clipper and map
  timing.js, crop.js mirror timing.py / crop.py (tests check crop against a shared fixture)
  motion.js      motion threshold → clip ranges, default threshold (JS only, no Python twin)
  histfilter.js  the Filter clips range histograms (log axis, min / max handles)
  keyframes.js   the Clipper's key-frame and object rows (settings shared with the map)
  framepane.js   the map's side panel for a key frame: strip, in / out, cut a clip
tests/           pytest; integration tests need ffmpeg, JS checks need node, the embedding test needs the model
```

The CLIP and t-SNE code is adapted from the `picky` project.

## Tests

```sh
.venv/bin/pytest
```
