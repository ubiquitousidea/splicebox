// Timeline preview: composites the active items onto a canvas at the
// timeline's aspect ratio, with their keyframed crops and cross-fades.
//
// Each item gets a media element from a small pool. Item i uses slot i % 3,
// so the two items in a cross-fade never share one, and the third slot
// preloads the next item. Video playback runs off the wall clock. A playing
// element is only re-seeked when it drifts, because seeking on every frame
// stutters. Audio follows the layer weights, so it cross-fades as well.
// The export is authoritative; this is a best-effort monitor.

import { active } from "./timing.js";
import { cropAt } from "./crop.js";

const SLOTS = 3;
const DRIFT = 0.2;      // seconds a playing video may wander before a re-seek
const MAX_W = 1280;     // preview canvas backing size cap

export class Preview {
  constructor(canvas, onTime) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onTime = onTime;
    this.tl = null;
    this.t = 0;
    this.playing = false;
    this.slots = Array.from({ length: SLOTS }, () => {
      const v = document.createElement("video");
      v.preload = "auto";
      v.playsInline = true;
      const slot = { video: v, sourceId: null, itemId: null, pendingTarget: null };
      v.addEventListener("loadedmetadata", () => {
        if (slot.pendingTarget != null) {
          v.currentTime = slot.pendingTarget;
          slot.pendingTarget = null;
        }
      });
      v.addEventListener("seeked", () => !this.playing && this.draw());
      v.addEventListener("loadeddata", () => !this.playing && this.draw());
      return slot;
    });
    this.images = new Map();   // source_id → HTMLImageElement
    this._raf = null;
  }

  setTimeline(tl) {
    const prevId = this.tl?.id;
    this.tl = tl;
    if (!tl) { this.stop(); this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height); return; }
    if (!tl.items.length || prevId !== tl.id) this.stop();
    const scale = Math.min(1, MAX_W / tl.width);
    const w = Math.round(tl.width * scale), h = Math.round(tl.height_px * scale);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    if (prevId !== tl.id) this.t = 0;
    this.t = Math.min(this.t, Math.max(0, tl.total - 1e-3));
    for (const s of this.slots) { s.itemId = null; s.pendingTarget = null; }  // items may have moved
    this.seek(this.t);
  }

  get aspect() { return this.tl.aspect_w / this.tl.aspect_h; }

  mediaFor(item) {
    if (item.kind === "image") {
      if (!this.images.has(item.source_id)) {
        const img = new Image();
        img.onload = () => !this.playing && this.draw();
        img.src = item.media_url;
        this.images.set(item.source_id, img);
      }
      return { el: this.images.get(item.source_id), w: (i) => i.naturalWidth, h: (i) => i.naturalHeight };
    }
    return null;
  }

  slotFor(index) {
    const item = this.tl.items[index];
    const slot = this.slots[index % SLOTS];
    if (slot.sourceId !== item.source_id) {
      slot.video.src = item.media_url;
      slot.sourceId = item.source_id;
      slot.itemId = null;
      slot.pendingTarget = null;
    }
    slot.itemId = item.id;
    return slot;
  }

  // Put each active (and the next) item's video at the right time.
  sync(hard) {
    if (!this.tl || !this.tl.items.length) return [];
    const layers = active(this.tl.items, this.t);
    const wanted = new Set();
    for (const l of layers) {
      const item = this.tl.items[l.index];
      if (item.kind !== "video") continue;
      const slot = this.slotFor(l.index);
      wanted.add(slot);
      const target = item.in_t + l.localT;
      const v = slot.video;
      if (hard || Math.abs(v.currentTime - target) > DRIFT) {
        if (v.readyState >= 1) {
          slot.pendingTarget = null;
          v.currentTime = target;
        } else {
          slot.pendingTarget = target;
        }
      }
      v.volume = Math.min(1, Math.max(0, l.weight));
      v.muted = !this.playing;
      if (this.playing && v.paused) v.play().catch(() => {});
    }
    // Preload the next item so a cut doesn't stall.
    const lastIdx = layers.length ? layers[layers.length - 1].index : -1;
    const next = this.tl.items[lastIdx + 1];
    if (next && next.kind === "video" && !layers.some((l) => l.index === lastIdx + 1)) {
      const slot = this.slotFor(lastIdx + 1);
      if (!wanted.has(slot)) {
        wanted.add(slot);
        slot.video.pause();
        if (slot.video.readyState >= 1 && Math.abs(slot.video.currentTime - next.in_t) > 0.05) {
          slot.video.currentTime = next.in_t;
        }
      }
    }
    for (const s of this.slots) if (!wanted.has(s)) s.video.pause();
    return layers;
  }

  draw(layers = null) {
    const { ctx, canvas } = this;
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (!this.tl || !this.tl.items.length) return;
    layers ??= active(this.tl.items, this.t);
    layers.forEach((l, i) => {
      const item = this.tl.items[l.index];
      let media, w, h;
      if (item.kind === "image") {
        const m = this.mediaFor(item);
        media = m.el; w = media.naturalWidth; h = media.naturalHeight;
      } else {
        media = this.slots[l.index % SLOTS].video;
        w = media.videoWidth; h = media.videoHeight;
      }
      if (!w || !h) return;
      const [x, y, cw, ch] = cropAt(item.crop_keys, l.localT, w, h, this.aspect);
      // Back layer opaque, front layer at its weight: the result is
      // a·front + (1−a)·back, the same blend the export does.
      ctx.globalAlpha = i === 0 ? 1 : l.weight;
      ctx.drawImage(media, x, y, cw, ch, 0, 0, canvas.width, canvas.height);
    });
    ctx.globalAlpha = 1;
  }

  seek(t) {
    if (!this.tl) return;
    this.t = Math.min(Math.max(0, t), Math.max(0, this.tl.total - 1e-3));
    const layers = this.sync(true);
    this.draw(layers);
    this.onTime?.(this.t);
  }

  play() {
    if (!this.tl || !this.tl.items.length) return;
    if (this.t >= this.tl.total - 0.05) this.t = 0;
    this.playing = true;
    let last = null;
    this.sync(true);
    const step = (now) => {
      if (!this.playing) return;
      const dt = last === null ? 0 : Math.max(0, (now - last) / 1000);
      last = now;
      this.t += dt;
      if (this.t >= this.tl.total) {
        this.t = Math.max(0, this.tl.total - 1e-3);
        this.stop();
        this.draw();
        this.onTime?.(this.t);
        return;
      }
      this.draw(this.sync(false));
      this.onTime?.(this.t);
      this._raf = requestAnimationFrame(step);
    };
    this._raf = requestAnimationFrame(step);
    this.onTime?.(this.t);
  }

  stop() {
    this.playing = false;
    cancelAnimationFrame(this._raf);
    for (const s of this.slots) { s.video.pause(); s.video.muted = true; }
    this.onTime?.(this.t);
  }

  toggle() { this.playing ? this.stop() : this.play(); }
}
