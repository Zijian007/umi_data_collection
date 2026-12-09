import {nearestIndex} from './math.mjs';
import {FramePreview, VideoPreview, canPlayOriginal, canPlayPreview, configureLensSelect, lensMedia, secondsInVideo} from './media.mjs';

// 第二路视频跟随主时间轴；画面解码不反过来改变左右手轨迹的时间。
export class CompanionVideo {
  constructor(root) {
    this.root = root; this.video = root.querySelector('video'); this.note = root.querySelector('[data-note]');
    this.frames = new FramePreview(root.querySelector('img'), () => {}, error => { this.note.textContent = error.message; });
    this.preview = new VideoPreview(url => {
      if (canPlayPreview(this.video)) {
        if (this.playing && !this.frameMode && !this.video.paused && this.video.readyState >= 3) {
          this.pendingPreviewUrl = url;
        } else {
          this.setSource(url, true);
        }
      } else if (this.lens === 'rear') this.fallback();
    }, error => {
      if (this.lens === 'rear') this.note.textContent = error.message;
    });
    this.lensSelect = root.querySelector('[data-lens]');
    this.lensSelect?.addEventListener('change', () => this.selectLens(this.lensSelect.value));
    const resumeSync = () => this.applyTarget();
    const flushPreview = () => {
      if (this.pendingPreviewUrl) this.setSource(this.pendingPreviewUrl, true);
    };
    this.video.addEventListener('loadedmetadata', resumeSync);
    this.video.addEventListener('seeked', resumeSync);
    this.video.addEventListener('waiting', flushPreview);
    this.video.addEventListener('stalled', flushPreview);
    this.video.addEventListener('ended', flushPreview);
    this.video.addEventListener('error', () => { if (this.recording && this.video.getAttribute('src')) this.fallback(); });
  }
  reset(recording = null) {
    this.recording = recording;
    this.root.hidden = !recording;
    this.time = recording?.times[0] ?? 0; this.playing = false; this.rate = 1;
    this.pendingPreviewUrl = null; this.rateCatchup = 1; this.lastHardSeek = -Infinity;
    if (this.lensSelect) configureLensSelect(this.lensSelect, recording, recording?.arm);
    if (recording) this.root.querySelector('[data-arm]').textContent = recording.arm === 'right' ? '右手' : '左手';
    this.selectLens('front');
  }
  selectLens(lens) {
    const media = lensMedia(this.recording, lens);
    if (lens === 'rear' && !media) return;
    this.media = media; this.lens = lens;
    this.generation = (this.generation || 0) + 1; this.playRequest = null;
    this.pendingPreviewUrl = null; this.rateCatchup = 1; this.lastHardSeek = -Infinity;
    this.preview.reset(); this.frames.reset();
    this.frameMode = false; this.video.hidden = false; this.video.pause();
    this.video.removeAttribute('src'); this.video.poster = media?.poster_url || ''; this.video.load();
    if (!media) return;
    if (lens === 'rear' && !media.video_url) {
      this.note.textContent = '正在准备环境镜头';
      this.preview.reset(media.preview_url);
      return;
    }
    this.note.textContent = media.video_url ? '' : '未保留视频';
    const webm = canPlayPreview(this.video);
    const ready = media.preview_video_url && webm;
    this.setSource(ready ? media.preview_video_url : media.video_url, Boolean(ready));
    if (!ready && media.preview_url && webm) this.preview.reset(media.preview_url);
    if (!ready && !canPlayOriginal(this.video)) this.fallback();
  }
  setSource(url, preview = false) {
    if (!this.recording || !url) return;
    this.generation++; this.playRequest = null;
    this.pendingPreviewUrl = null; this.rateCatchup = 1; this.lastHardSeek = -Infinity;
    this.frames.reset(); this.frameMode = false; this.video.hidden = false;
    this.video.preload = preview ? 'auto' : 'metadata';
    this.video.src = url; this.video.load(); this.note.textContent = '';
  }
  fallback() {
    if (!this.media?.frame_url || this.frameMode) return;
    this.pendingPreviewUrl = null;
    this.frameMode = true; this.video.pause(); this.video.removeAttribute('src'); this.video.load(); this.video.hidden = true;
    this.frames.reset(this.media.frame_url); this.note.textContent = '兼容画面 · 跟随任务时间';
    this.synchronize(this.time, this.playing, this.rate);
  }
  synchronize(time, playing = false, rate = 1) {
    this.time = time; this.playing = playing; this.rate = rate;
    this.applyTarget();
  }
  applyTarget() {
    if (!this.recording) return;
    if (!this.playing && this.pendingPreviewUrl) {
      this.setSource(this.pendingPreviewUrl, true);
      return;
    }
    const {time, playing, rate} = this;
    const seconds = secondsInVideo(this.recording, time);
    if (this.frameMode) {
      const index = nearestIndex(this.recording.times, time);
      const frameSeconds = secondsInVideo(this.recording, this.recording.times[index]);
      this.frames.request(index, frameSeconds); return;
    }
    const video = this.video;
    if (!playing && !video.paused) video.pause();
    if (video.readyState < 1 || video.seeking) return;
    const target = Number.isFinite(video.duration) ? Math.min(seconds, video.duration) : seconds;
    const drift = target - video.currentTime;
    const absDrift = Math.abs(drift);
    if (!playing) {
      this.rateCatchup = 1;
      if (Math.abs((video.playbackRate || 0) - rate) > 1e-4) video.playbackRate = rate;
      if (absDrift > .001) video.currentTime = target;
      return;
    }
    if (video.paused) {
      this.rateCatchup = 1;
      if (Math.abs((video.playbackRate || 0) - rate) > 1e-4) video.playbackRate = rate;
      if (absDrift > .05) video.currentTime = target;
      if (!this.playRequest) {
        const generation = this.generation;
        this.playRequest = video.play().catch(error => {
          if (generation === this.generation && this.playing && error.name !== 'AbortError') this.fallback();
        }).finally(() => {
          if (generation === this.generation) this.playRequest = null;
        });
      }
      return;
    }
    const now = performance.now();
    if (absDrift > .5 && now - (this.lastHardSeek ?? -Infinity) > 600) {
      this.lastHardSeek = now;
      this.rateCatchup = 1;
      if (Math.abs((video.playbackRate || 0) - rate) > 1e-4) video.playbackRate = rate;
      video.currentTime = target;
      return;
    }
    if (absDrift > .06) this.rateCatchup = drift > 0 ? 1.08 : .92;
    else if (absDrift <= .04) this.rateCatchup = 1;
    const desiredRate = Number((rate * (this.rateCatchup || 1)).toFixed(4));
    if (Math.abs((video.playbackRate || 0) - desiredRate) > 1e-4) {
      video.playbackRate = desiredRate;
    }
  }
}
