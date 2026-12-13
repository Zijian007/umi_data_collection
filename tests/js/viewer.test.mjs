import test from 'node:test';
import assert from 'node:assert/strict';
import {nearestIndex, rotateQuaternion, formatTime, niceStep} from '../../umi/viewer/static/math.mjs';
import {TrajectoryScene} from '../../umi/viewer/static/scene.mjs';
import {CompanionVideo} from '../../umi/viewer/static/paired.mjs';
import {createPlayback} from '../../umi/viewer/static/playback.mjs';
import {tagDistanceReadout} from '../../umi/viewer/static/measurements.mjs';
import {formatFrameDiagnostics, frameQuality, qualitySegments} from '../../umi/viewer/static/quality.mjs';
import {seriesBounds, validSegments} from '../../umi/viewer/static/chart.mjs';

test('tag distances retain missing values and follow each arm clock', () => {
  assert.deepEqual(tagDistanceReadout({times: [0]}, 0), {isVisible: false, text: '—'});
  const recording = {times: [.1, .2], primary_arm: 'left',
    tag_distance: {distance_mm: [0, null], valid: [true, false]},
    companion: {arm: 'right', times: [0, .1, .2],
      tag_distance: {distance_mm: [10, 11, 12], valid: [true, true, true]}}};
  assert.deepEqual(tagDistanceReadout(recording, 0), {isVisible: true, text: '左 0.00 / 右 11.00'});
  assert.deepEqual(tagDistanceReadout(recording, 1), {isVisible: true, text: '左 — / 右 12.00'});
});

test('video time maps to nearest trajectory frame including boundaries', () => {
  assert.equal(nearestIndex([0, .1, .2, .3], .18), 2);
  assert.equal(nearestIndex([0, .1, .2, .3], -1), 0);
  assert.equal(nearestIndex([0, .1, .2, .3], 1), 3);
});
test('xyzw quaternion rotates local pose axes into world coordinates', () => {
  const result = rotateQuaternion([1, 0, 0], [0, 0, Math.SQRT1_2, Math.SQRT1_2]);
  assert.ok(Math.abs(result[0]) < 1e-12);
  assert.ok(Math.abs(result[1] - 1) < 1e-12);
  assert.deepEqual(rotateQuaternion([1, 2, 3], [0, 0, 0, 1]), [1, 2, 3]);
});
test('time labels and grid spacing are stable', () => {
  assert.equal(formatTime(34.701), '00:34.70');
  assert.equal(formatTime(61.25), '01:01.25');
  assert.equal(niceStep(.094), .1);
});

test('raw maps keep their own bounds and never mix in the metric trajectory', () => {
  const scene = Object.create(TrajectoryScene.prototype);
  scene.recording = {times: [0, .5, 1], tracks: {flange: {position: [[1000, 1000, 1000], [1001, 1001, 1001]]}}};
  scene.track = 'flange'; scene.showMap = true;
  scene.map = {coordinates: 'map', bounds: [[0, 0, 0], [2, 2, 2]], keyframes: []};
  scene.fit();
  assert.equal(scene.rawMap, true);
  assert.deepEqual(scene.center, [1, 1, 1]);
  scene.showMap = false; scene.fit();
  assert.equal(scene.rawMap, false);
  assert.deepEqual(scene.center, [1000.5, 1000.5, 1000.5]);
});

test('clicking a keyframe in an unaligned map seeks its corresponding video time', () => {
  const scene = Object.create(TrajectoryScene.prototype);
  scene.canvas = {getBoundingClientRect: () => ({left: 0, top: 0})};
  scene.project = point => point;
  scene.recording = {times: [0, .5, 1]}; scene.showMap = true;
  scene.map = {coordinates: 'map', keyframes: [{position: [20, 30, 0], time: .52}]};
  let picked = -1; scene.onPick = index => { picked = index; };
  scene.pick({clientX: 20, clientY: 30});
  assert.equal(picked, 1);
});

test('map axes use the same similarity transform as aligned points', () => {
  const scene = Object.create(TrajectoryScene.prototype);
  scene.span = 10; scene.showMap = true;
  scene.map = {coordinates: 'trajectory', alignment: {scale: 2,
    rotation: [[0, -1, 0], [1, 0, 0], [0, 0, 1]], translation: [3, 4, 5]}};
  const frame = scene.mapAxes();
  assert.deepEqual(frame.origin, [3, 4, 5]);
  assert.equal(frame.length, 1);
  assert.deepEqual(frame.axes.map(axis => axis.end), [[3, 6, 5], [1, 4, 5], [3, 4, 7]]);
  scene.map = {coordinates: 'map'};
  const raw = scene.mapAxes();
  assert.deepEqual(raw.origin, [0, 0, 0]);
  assert.deepEqual(raw.axes.map(axis => axis.end), [[2, 0, 0], [0, 2, 0], [0, 0, 2]]);
  scene.showMap = false;
  assert.equal(scene.mapAxes(), null);
});

test('map origin stays in view when axes are enabled', () => {
  const scene = Object.create(TrajectoryScene.prototype);
  scene.recording = {tracks: {flange: {position: [[100, 100, 100], [102, 102, 102]]}}};
  scene.track = 'flange'; scene.showMap = true; scene.showMapAxes = true; scene.span = 1;
  scene.map = {coordinates: 'map', bounds: [[100, 100, 100], [102, 102, 102]], keyframes: []};
  scene.fit();
  assert.deepEqual(scene.center, [51, 51, 51]);
  scene.showMapAxes = false; scene.fit();
  assert.deepEqual(scene.center, [101, 101, 101]);
});

test('world axes stay at the metric origin while map axes follow the alignment', () => {
  const scene = Object.create(TrajectoryScene.prototype);
  scene.recording = {}; scene.span = 10; scene.showMap = true;
  scene.map = {index: 2, coordinates: 'trajectory', alignment: {scale: 2,
    rotation: [[0, -1, 0], [1, 0, 0], [0, 0, 1]], translation: [3, 4, 5]}};
  const world = scene.worldAxes(), map = scene.mapAxes();
  assert.deepEqual(world.origin, [0, 0, 0]);
  assert.deepEqual(map.origin, [3, 4, 5]);
  assert.equal(world.unit, 'm');
  assert.equal(map.unit, '地图单位');
  assert.deepEqual(world.axes.map(axis => axis.end), [[world.length, 0, 0], [0, world.length, 0], [0, 0, world.length]]);
  assert.equal(map.originLabel, 'O_map2');
  scene.map = {coordinates: 'map'};
  assert.equal(scene.worldAxes(), null);
  scene.showMap = false;
  assert.deepEqual(scene.worldAxes().origin, [0, 0, 0]);
});

test('fitting both frames includes both origins without mixing their coordinates', () => {
  const scene = Object.create(TrajectoryScene.prototype);
  scene.recording = {tracks: {flange: {position: [[100, 100, 100], [102, 102, 102]]}}};
  scene.track = 'flange'; scene.span = 1; scene.showMap = true;
  scene.showMapAxes = true; scene.showWorldAxes = true;
  scene.map = {coordinates: 'trajectory', bounds: [[100, 100, 100], [102, 102, 102]], keyframes: [],
    alignment: {scale: 1, rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], translation: [104, 104, 104]}};
  scene.fit();
  for (const frame of [scene.worldAxes(), scene.mapAxes()]) {
    for (const point of [frame.origin, ...frame.axes.map(axis => axis.end)]) {
      assert.ok(point.every((value, k) => Math.abs(value - scene.center[k]) <= scene.span / 2));
    }
  }
  scene.showWorldAxes = false; scene.fit();
  assert.ok(scene.center.every(value => value > 100));
  scene.showMapAxes = false; scene.fit();
  assert.deepEqual(scene.center, [101, 101, 101]);
});

import {FramePreview, VideoPreview} from '../../umi/viewer/static/media.mjs';

test('ready browser preview is loaded without polling again', async () => {
  const urls = [];
  const preview = new VideoPreview(url => urls.push(url), error => { throw error; }, {
    fetcher: async () => ({ok: true, json: async () => ({status: 'ready', url: '/preview.webm'})}),
  });
  await preview.reset('/status');
  assert.deepEqual(urls, ['/preview.webm']);
  assert.equal(preview.url, null);
  preview.reset();
});

test('switching recordings discards an old preview response', async () => {
  let finishOld; const urls = [];
  const preview = new VideoPreview(url => urls.push(url), error => { throw error; }, {
    fetcher: url => url === '/old' ? new Promise(resolve => { finishOld = resolve; })
      : Promise.resolve({ok: true, json: async () => ({status: 'ready', url: '/new.webm'})}),
  });
  const old = preview.reset('/old');
  await preview.reset('/new');
  finishOld({ok: true, json: async () => ({status: 'ready', url: '/old.webm'})});
  await old;
  assert.deepEqual(urls, ['/new.webm']);
  preview.reset();
});

function imageStub() { return {hidden: true, removeAttribute() { this.src = ''; }}; }
function jpegResponse() { return {ok: true, blob: async () => new Blob(['jpeg'], {type: 'image/jpeg'})}; }

test('compatibility frames coalesce pending requests and present matching indices', async () => {
  let resolveFirst; const frames = []; const requests = [];
  const preview = new FramePreview(imageStub(), index => frames.push(index), error => { throw error; }, {
    fetcher: url => { requests.push(url); return requests.length === 1 ? new Promise(resolve => { resolveFirst = resolve; }) : Promise.resolve(jpegResponse()); },
    decode: async () => {},
  });
  preview.reset('/frame');
  preview.request(1, .1); clearTimeout(preview.timer);
  const first = preview.pump();
  preview.request(2, .2); preview.request(3, .3);
  resolveFirst(jpegResponse()); await first; clearTimeout(preview.timer);
  await preview.pump();
  assert.deepEqual(frames, [1, 3]);
  assert.deepEqual(requests, ['/frame?t=0.100000', '/frame?t=0.300000']);
  assert.equal(preview.image.hidden, false);
  preview.reset();
});

test('switching recordings prevents an old image from overwriting the new recording', async () => {
  let resolveFetch; const frames = [];
  const preview = new FramePreview(imageStub(), i => frames.push(i), error => { throw error; }, {
    fetcher: () => new Promise(resolve => { resolveFetch = resolve; }), decode: async () => {},
  });
  preview.reset('/old'); preview.request(20, 2); clearTimeout(preview.timer);
  const old = preview.pump(); preview.reset('/new');
  resolveFetch(jpegResponse()); await old;
  assert.deepEqual(frames, []); assert.equal(preview.image.hidden, true);
  preview.reset();
});

test('decode failures surface a useful message and stop retrying', async () => {
  let message = '';
  const preview = new FramePreview(imageStub(), () => {}, error => { message = error.message; }, {
    fetcher: async () => ({ok: false, json: async () => ({error: 'FFmpeg 不可用'})}), decode: async () => {},
  });
  preview.reset('/frame'); preview.request(0, 0); clearTimeout(preview.timer); await preview.pump();
  assert.equal(message, 'FFmpeg 不可用'); assert.equal(preview.url, null);
  preview.reset();
});

test('companion playback keeps the explicit offset after trimming to common episode time', async () => {
  const image = imageStub(), note = {}, arm = {}, attributes = new Map();
  const video = {readyState: 2, currentTime: 0, paused: true, seeking: false,
    pause() { this.paused = true; }, play() { this.paused = false; return Promise.resolve(); }, load() {},
    addEventListener() {}, removeAttribute(name) { attributes.delete(name); }, getAttribute(name) { return attributes.get(name); },
    canPlayType() { return 'probably'; }, set src(value) { attributes.set('src', value); }};
  const root = {querySelector(selector) { return {'video': video, 'img': image, '[data-note]': note, '[data-arm]': arm}[selector]; }};
  const preview = new CompanionVideo(root);
  preview.reset({arm: 'right', times: [.2, .3, .4], video_time_offset_s: .15, video_url: '/right.mp4', frame_url: '/right/frame'});
  preview.synchronize(.35, false);
  assert.ok(Math.abs(video.currentTime-.2) < 1e-10);
  preview.synchronize(.4, true, 2);
  await Promise.resolve();
  assert.equal(video.paused, false); assert.equal(video.playbackRate, 2);
  const requests = [];
  preview.frames.request = (index, seconds) => requests.push({index, seconds});
  preview.fallback(); preview.synchronize(.31, false);
  assert.equal(requests.at(-1).index, 1);
  assert.ok(Math.abs(requests.at(-1).seconds-.15) < 1e-10);
  preview.reset(); assert.equal(root.hidden, true); assert.equal(video.paused, true);
});

test('companion seeked event applies the most recent paused target', () => {
  const listeners = {};
  const video = {
    readyState: 2, paused: true, seeking: false, time: 0,
    get currentTime() { return this.time; },
    set currentTime(seconds) { this.seeking = true; this.time = seconds; },
    pause() {}, load() {}, canPlayType() { return 'probably'; }, removeAttribute() {},
    addEventListener(name, handler) { listeners[name] = handler; },
  };
  const root = {querySelector(selector) {
    if (selector === 'video') return video;
    if (selector === 'img') return imageStub();
    return selector === '[data-lens]' ? null : {};
  }};
  const player = new CompanionVideo(root);
  player.reset({arm: 'right', times: [.2, .3, .4, .5], video_time_offset_s: .15, video_url: '/right.mp4'});
  for (const time of [.2, .3, .5]) player.synchronize(time);
  assert.ok(Math.abs(video.currentTime - .05) < 1e-12);
  video.seeking = false;
  listeners.seeked();
  assert.ok(Math.abs(video.currentTime - .35) < 1e-12);
});

test('playback keeps the task time when either video changes lens', async context => {
  class Element extends EventTarget {
    constructor() {
      super();
      this.attributes = new Map();
      this.children = new Map();
      this.paused = true;
      this.currentTime = 0;
      this.readyState = 2;
      this.duration = 10;
    }
    querySelector(selector) {
      if (!this.children.has(selector)) this.children.set(selector, new Element());
      return this.children.get(selector);
    }
    get currentSrc() { return this.getAttribute('src') || ''; }
    set src(value) { this.setAttribute('src', value); }
    setAttribute(name, value) { this.attributes.set(name, value); }
    getAttribute(name) { return this.attributes.get(name); }
    removeAttribute(name) { this.attributes.delete(name); }
    pause() { this.paused = true; }
    async play() { this.paused = false; }
    load() {}
    canPlayType() { return 'probably'; }
  }

  const originalDocument = globalThis.document, originalAnimation = globalThis.requestAnimationFrame;
  globalThis.document = new Element();
  let tick;
  globalThis.requestAnimationFrame = callback => { tick = callback; };
  context.after(() => {
    globalThis.document = originalDocument;
    globalThis.requestAnimationFrame = originalAnimation;
  });

  const root = new Element();
  const element = id => root.querySelector(id);
  element('rate').value = '2';
  const primary = element('video');
  const companion = element('companion-video');
  const frames = [];
  const playback = createPlayback(element, {renderFrame: index => frames.push(index), message: assert.fail});
  playback.load({
    times: [.4, .5, .6, .7], video_time_offset_s: .2, primary_arm: 'left',
    video_url: '/left-front.mp4', rear: {video_url: '/left-rear.mp4'},
    companion: {
      times: [.3, .4, .5, .6, .7], video_time_offset_s: .1, arm: 'right',
      video_url: '/right-front.mp4', rear: {video_url: '/right-rear.mp4'},
    },
  });
  primary.dispatchEvent(new Event('loadedmetadata'));
  playback.seek(1);
  assert.equal(frames.at(-1), 1);
  assert.ok(Math.abs(primary.currentTime - .3) < 1e-10);
  const right = companion.querySelector('video');
  assert.ok(Math.abs(right.currentTime - .4) < 1e-10);

  await playback.toggle();
  for (const select of [element('primary-lens'), companion.querySelector('[data-lens]')]) {
    assert.equal(select.querySelector('[value="rear"]').disabled, false);
    select.value = 'rear';
    select.dispatchEvent(new Event('change'));
  }
  primary.dispatchEvent(new Event('loadedmetadata'));
  right.dispatchEvent(new Event('loadedmetadata'));
  assert.equal(primary.currentSrc, '/left-rear.mp4');
  assert.equal(right.currentSrc, '/right-rear.mp4');
  assert.ok(Math.abs(primary.currentTime - .3) < 1e-10);
  assert.ok(Math.abs(right.currentTime - .4) < 1e-10);
  assert.equal(primary.paused, false);
  assert.equal(right.paused, false);
  assert.equal(right.playbackRate, 2);

  primary.currentTime = .4;
  tick(performance.now());
  assert.equal(frames.at(-1), 2);
  playback.pause();
  assert.equal(right.paused, true);
});

test('quality segments use each hand exposure timestamps and preserve explicit poster support', () => {
  const summary = {mode: 'poster', reconstruction_backend: 'poster_vio'};
  const frames = [
    {constraint: 'full', position_source: 'visual'},
    {constraint: 'imu', position_source: 'poster'},
    {constraint: 'imu', position_source: 'imu'},
    {constraint: 'imu', position_source: 'imu'},
  ];
  assert.deepEqual(qualitySegments([-.25, .25, .75, 1.25], frames, summary, -.125, 1), [
    {start: -.125, end: 0, kind: 'natural'},
    {start: 0, end: .5, kind: 'poster'},
    {start: .5, end: 1, kind: 'imu'},
  ]);
  assert.equal(frameQuality({constraint: 'full'}, {mode: 'scene'}), 'map');
  assert.equal(frameQuality({constraint: 'full'}, summary), 'natural');
  assert.equal(frameQuality({constraint: 'rot', position_source: 'imu'}, summary), 'rot');
  assert.equal(frameQuality(undefined, summary), 'unknown');
});

test('posterBoard returns geometry when showPoster is true and fit includes poster corners', () => {
  const board = {
    size_m: [1.0, 1.5],
    corners: [[-0.5, 0, 0.75], [0.5, 0, 0.75], [0.5, 0, -0.75], [-0.5, 0, -0.75]],
    center: [0, 0, 0], top_midpoint: [0, 0, 0.75], normal: [0, -1, 0],
  };
  const scene = Object.create(TrajectoryScene.prototype);
  scene.recording = {tracks: {flange: {position: [[0, -0.1, 0], [0, -0.2, 0]]}}, poster_board: board};
  scene.track = 'flange'; scene.showMap = false; scene.showPoster = true;
  assert.equal(scene.posterBoard(), board);
  scene.fit();
  assert.ok(scene.span >= 1.5);
  scene.showPoster = false;
  assert.equal(scene.posterBoard(), null);
  scene.fit();
  assert.ok(scene.span < 0.5);
  scene.showPoster = true; scene.showMap = true; scene.map = {coordinates: 'map', bounds: [[0, 0, 0], [1, 1, 1]], keyframes: []};
  assert.equal(scene.posterBoard(), null);
});

test('chart seriesBounds and validSegments handle zeroBase, signed heights, and null gaps', () => {
  const speed = seriesBounds([0.1, 0.4, null], [0.2, 0.8], {zeroBase: true});
  assert.equal(speed.min, 0);
  assert.ok(Math.abs(speed.max - 0.8 * 1.15) < 1e-12);

  const height = seriesBounds([-0.2, 0.3], [-0.4, 0.1], {zeroBase: false});
  assert.ok(height.min < -0.4 && height.max > 0.3);

  const segs = validSegments([0, 1, 2, 3, 4, 5], [10, 11, null, 12, null, 15], 1);
  assert.deepEqual(segs, [[0, 1], [3], [5]]);
});

test('poster_vio 3D diagnostics match active rays, cross base_tags, and keep camera framing stable', () => {
  const board = {
    size_m: [1.0, 1.5],
    corners: [[-0.5, 0, 0.75], [0.5, 0, 0.75], [0.5, 0, -0.75], [-0.5, 0, -0.75]],
    center: [0, 0, 0], top_midpoint: [0, 0, 0.75], normal: [0, -1, 0],
  };
  const scene = Object.create(TrajectoryScene.prototype);
  scene.recording = {
    times: [0.0, 0.1, 0.4],
    primary_arm: 'left',
    poster_board: board,
    tracks: {
      flange: {position: [[0, 0.3, 0], [0, 0.3, 0], [0, 0.3, 0]], quaternion: [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]]},
      camera: {position: [[0.1, 0.3, 0], [0.1, 0.3, 0], [0.1, 0.3, 0]], quaternion: [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]]},
      imu: {position: [[0.1, 0.32, 0], [0.1, 0.32, 0], [0.1, 0.32, 0]], quaternion: [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]]},
    },
    companion: {arm: 'right'},
    companion_tracks: {
      flange: {position: [[0.2, 0.3, 0], [0.2, 0.3, 0], [0.2, 0.3, 0]], quaternion: [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]]},
      camera: {position: [[0.2, 0.28, 0], [0.2, 0.28, 0], [0.2, 0.28, 0]], quaternion: [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]]},
      imu: {position: [[0.2, 0.3, 0], [0.2, 0.3, 0], [0.2, 0.3, 0]], quaternion: [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]]},
    },
  };
  scene.track = 'flange';
  scene.showMap = false;
  scene.showPoster = true;
  scene.showRays = true;
  scene.showLandmarks = true;
  scene.showCulled = true;
  scene.index = 1;
  scene.fit();
  const baseSpan = scene.span;

  const viz = {
    available: true,
    ray_window_s: 0.065,
    poster_tags: [
      {id: 12, corners: [[0, 0, 0], [0, 0.1, 0], [0, 0.1, 0.1], [0, 0, 0.1]], center: [0, 0.05, 0.05], observed: true},
      {id: 13, corners: [[0, 0.2, 0], [0, 0.3, 0], [0, 0.3, 0.1], [0, 0.2, 0.1]], center: [0, 0.25, 0.05], observed: false},
    ],
    landmarks: {
      retained: [[0.02, 0.1, 0.1], [5.0, 5.0, 5.0]],
      culled: [[0.05, 0.2, -0.1]],
      retained_count: 2,
      culled_count: 1,
      source: 'optimized',
    },
    arms: {
      left: {
        rear_offset_imu_m: [0.0, -0.02, 0.0],
        poster_epochs: [[0.11, [12]]],
        base_tag: null,
      },
      right: {
        rear_offset_imu_m: [0.0, 0.0, 0.0],
        poster_epochs: [],
        base_tag: {
          id: 2,
          size_m: 0.022,
          corners_imu_m: [[-0.01, 0.01, 0], [0.01, 0.01, 0], [0.01, -0.01, 0], [-0.01, -0.01, 0]],
        },
      },
    },
    cross_base_epochs: [[0.09, 'left', 'right']],
  };
  scene.draw = () => {};
  scene.setVioViz(viz);
  scene.fit();
  assert.equal(scene.span, baseSpan);

  // At index=1 (t=0.10s), both poster tag 12 (epoch 0.11s) and cross left->right (epoch 0.09s) are active.
  const active = scene.activeVioObservations();
  assert.deepEqual([...active.activeTagIds], [12]);
  assert.deepEqual(active.posterByArm, {left: [12]});
  assert.deepEqual(active.crossPairs, [['left', 'right']]);

  const drawnLines = [];
  scene.line = (a, b, color) => drawnLines.push({a, b, color});
  scene.project = p => [p[0] * 100, p[1] * 100, 0];
  scene.ctx = {
    save() {}, restore() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {},
    fill() {}, stroke() {}, arc() {}, fillRect() {},
  };
  scene.drawVioRays(1, active);
  // 1 gold poster ray from left rear lens ([0.1, 0.30, 0]) -> tag 12 center ([0, 0.05, 0.05])
  // + 4 cyan cross-arm base_tag rays from left front camera ([0.1, 0.3, 0]) -> right wrist base_tag corners
  assert.equal(drawnLines.length, 5);
  assert.deepEqual(drawnLines[0].a, [0.1, 0.3, 0]);
  assert.deepEqual(drawnLines[0].b, [0, 0.05, 0.05]);
  assert.equal(drawnLines.slice(1).length, 4);

  // At index=2 (t=0.40s, blind-spot gap), all active rays turn off cleanly.
  scene.index = 2;
  const gapObs = scene.activeVioObservations();
  assert.equal(gapObs.activeTagIds.size, 0);
  assert.deepEqual(gapObs.crossPairs, []);
});

test('companion active playback uses smooth rate catch-up instead of 0.15s GOP hard-seeks', async () => {
  const listeners = {};
  let rateWrites = 0, seekWrites = 0, currentRate = 1, currentTime = 1.0;
  const video = {
    readyState: 4, paused: true, seeking: false, preload: '',
    get playbackRate() { return currentRate; },
    set playbackRate(v) { rateWrites++; currentRate = v; },
    get currentTime() { return currentTime; },
    set currentTime(v) { seekWrites++; currentTime = v; },
    pause() { this.paused = true; },
    play() { this.paused = false; return Promise.resolve(); },
    load() {}, canPlayType() { return 'probably'; }, removeAttribute() {}, getAttribute() { return '/right.mp4'; },
    addEventListener(name, handler) { listeners[name] = handler; },
  };
  const root = {querySelector(selector) {
    if (selector === 'video') return video;
    if (selector === 'img') return imageStub();
    return selector === '[data-lens]' ? null : {};
  }};
  const player = new CompanionVideo(root);
  player.reset({arm: 'right', times: [0, 1, 2, 3], video_time_offset_s: 0, video_url: '/right.mp4'});
  assert.equal(video.preload, 'metadata');

  // Start playback near currentTime=1.0 (drift=0.02s -> no initial seek)
  player.synchronize(1.02, true, 1);
  await Promise.resolve();
  assert.equal(video.paused, false);
  const initialSeeks = seekWrites;
  const writesBeforeSteady = rateWrites;

  // Steady sync within 40ms writes neither currentTime nor playbackRate
  player.synchronize(1.02, true, 1);
  player.synchronize(1.03, true, 1);
  assert.equal(seekWrites, initialSeeks);
  assert.equal(rateWrites, writesBeforeSteady);

  // Moderate lag (0.20s > 0.15s) uses +8% rate catch-up WITHOUT hard-seeking
  player.synchronize(1.20, true, 1);
  assert.equal(seekWrites, initialSeeks);
  assert.ok(Math.abs(video.playbackRate - 1.08) < 1e-6);

  // Once caught up within 40ms, restores nominal rate
  currentTime = 1.18;
  player.synchronize(1.20, true, 1);
  assert.ok(Math.abs(video.playbackRate - 1.0) < 1e-6);

  // Large drift (>0.5s) performs a single hard seek
  player.synchronize(2.0, true, 1);
  assert.equal(seekWrites, initialSeeks + 1);
  assert.ok(Math.abs(video.currentTime - 2.0) < 1e-10);

  // Background WebM preview finishing during smooth playback defers reload until pause
  player.preview.onReady('/right.webm');
  assert.equal(player.pendingPreviewUrl, '/right.webm');
  assert.equal(video.preload, 'metadata');
  player.synchronize(2.0, false, 1);
  assert.equal(player.pendingPreviewUrl, null);
  assert.equal(video.preload, 'auto');
});

test('primary playback coalesces rapid slider seeks and defers preview swap during healthy playback', async context => {
  class Element extends EventTarget {
    constructor() {
      super();
      this.attributes = new Map();
      this.children = new Map();
      this.paused = true;
      this.seeking = false;
      this._time = 0;
      this.seekTargets = [];
      this.readyState = 4;
      this.duration = 10;
    }
    get currentTime() { return this._time; }
    set currentTime(v) {
      this._time = v;
      this.seekTargets.push(v);
      if (this.simulateAsyncSeek) this.seeking = true;
    }
    querySelector(selector) {
      if (!this.children.has(selector)) this.children.set(selector, new Element());
      return this.children.get(selector);
    }
    get currentSrc() { return this.getAttribute('src') || ''; }
    set src(value) { this.setAttribute('src', value); }
    setAttribute(name, value) { this.attributes.set(name, value); }
    getAttribute(name) { return this.attributes.get(name); }
    removeAttribute(name) { this.attributes.delete(name); }
    pause() { this.paused = true; }
    async play() { this.paused = false; }
    load() {}
    canPlayType() { return 'probably'; }
  }

  const originalDocument = globalThis.document, originalAnimation = globalThis.requestAnimationFrame;
  const originalFetch = globalThis.fetch;
  globalThis.document = new Element();
  globalThis.requestAnimationFrame = () => {};
  let resolvePreview;
  globalThis.fetch = () => new Promise(resolve => { resolvePreview = resolve; });
  context.after(() => {
    globalThis.document = originalDocument;
    globalThis.requestAnimationFrame = originalAnimation;
    globalThis.fetch = originalFetch;
  });

  const root = new Element();
  const element = id => root.querySelector(id);
  element('rate').value = '1';
  const primary = element('video');
  const playback = createPlayback(element, {renderFrame() {}, message: assert.fail});
  playback.load({
    times: [0, .1, .2, .3, .4], video_time_offset_s: 0, primary_arm: 'left',
    video_url: '/left.mp4', preview_url: '/api/preview/left',
  });
  primary.dispatchEvent(new Event('loadedmetadata'));
  assert.equal(primary.preload, 'metadata');

  // Rapid scrubbing while primary.seeking is true coalesces intermediate targets
  primary.seekTargets.length = 0;
  primary.simulateAsyncSeek = true;
  playback.seek(1);
  playback.seek(2);
  playback.seek(4);
  assert.deepEqual(primary.seekTargets, [.1]);
  primary.seeking = false;
  primary.dispatchEvent(new Event('seeked'));
  assert.deepEqual(primary.seekTargets, [.1, .4]);
  primary.seeking = false;
  primary.simulateAsyncSeek = false;

  // Start active playback on raw MP4; when WebM preview finishes, do not interrupt mid-playback
  await playback.toggle();
  assert.equal(primary.paused, false);
  assert.equal(primary.currentSrc, '/left.mp4');
  resolvePreview({ok: true, json: async () => ({status: 'ready', url: '/left.webm'})});
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(primary.currentSrc, '/left.mp4');
  assert.equal(primary.paused, false);

  // Pausing immediately swaps to the cached WebM preview
  playback.pause();
  assert.equal(primary.currentSrc, '/left.webm');
  assert.equal(primary.preload, 'auto');
});

test('createLibrary filters all/active/excluded entries and updates exclusion state in place', async context => {
  const {createLibrary} = await import('../../umi/viewer/static/library.mjs');

  class FakeElement extends EventTarget {
    constructor(tag = 'div', dataset = {}) {
      super();
      this.tagName = tag.toUpperCase();
      this.dataset = {...dataset};
      this.children = [];
      this.attributes = new Map();
      this.className = '';
      this.textContent = '';
      this.value = '';
      this.disabled = false;
      this.title = '';
      this.classList = {
        toggle: (name, force) => {
          const set = new Set(this.className.split(/\s+/).filter(Boolean));
          if (force) set.add(name); else set.delete(name);
          this.className = [...set].join(' ');
        },
        contains: name => this.className.split(/\s+/).includes(name),
      };
    }
    get ownerDocument() { return {createElement: tag => new FakeElement(tag)}; }
    append(...nodes) { this.children.push(...nodes); }
    replaceChildren(...nodes) { this.children = [...nodes]; }
    setAttribute(k, v) { this.attributes.set(k, v); }
    querySelector(selector) {
      const m = selector.match(/^\[data-filter-count="([^"]+)"\]$/);
      if (m) return this._counts?.get(m[1]) || null;
      return null;
    }
    querySelectorAll(selector) {
      if (selector === '[data-filter]') return this._buttons || [];
      return [];
    }
  }

  const originalFetch = globalThis.fetch;
  const originalLocation = globalThis.location;
  globalThis.location = {href: 'http://127.0.0.1:9092/'};
  globalThis.fetch = async () => ({
    ok: true,
    json: async () => ({
      root: '/scenes/demo',
      recordings: [
        {id: 'a', name: 'demo/kit/b1/take_001', path: 'b1/take_001/results', status: 'ok', available: true, excluded: true, excludable: true, duration: 5, rows: 100},
        {id: 'b', name: 'demo/kit/b1/take_002', path: 'b1/take_002/results', status: 'ok', available: true, excluded: false, excludable: true, duration: 6, rows: 120},
      ],
    }),
  });
  context.after(() => {
    globalThis.fetch = originalFetch;
    globalThis.location = originalLocation;
  });

  const filters = new FakeElement('div');
  filters._counts = new Map();
  filters._buttons = ['all', 'active', 'excluded'].map(key => {
    const btn = new FakeElement('button', {filter: key});
    const span = new FakeElement('span');
    filters._counts.set(key, span);
    btn.append(span);
    return btn;
  });

  const list = new FakeElement('div');
  const selected = [];
  const library = createLibrary({
    search: new FakeElement('input'),
    count: new FakeElement('span'),
    list,
    root: new FakeElement('span'),
    refreshButton: new FakeElement('button'),
    filters,
    onSelect: async id => { selected.push(id); },
    onError: assert.fail,
  });

  await library.refresh(true);
  // 首次自动选中优先跳过已排除的 take_001，选中有效的 take_002
  assert.deepEqual(selected, ['b']);
  assert.equal(filters._counts.get('all').textContent, '2');
  assert.equal(filters._counts.get('active').textContent, '1');
  assert.equal(filters._counts.get('excluded').textContent, '1');
  assert.equal(list.children.length, 2);
  assert.ok(list.children[0].className.includes('excluded'));
  assert.ok(!list.children[1].className.includes('excluded'));

  // 切换到「有效」只显示 take_002
  filters._buttons[1].dispatchEvent(new Event('click'));
  assert.equal(list.children.length, 1);

  // 原地更新 take_002 为已排除后，计数与列表同步刷新
  library.updateEntry('b', {excluded: true});
  assert.equal(filters._counts.get('active').textContent, '0');
  assert.equal(filters._counts.get('excluded').textContent, '2');
  assert.equal(list.children.length, 1);
  assert.equal(list.children[0].className, 'empty-list');

  // 切换到「已排除」显示全部 2 条
  filters._buttons[2].dispatchEvent(new Event('click'));
  assert.equal(list.children.length, 2);
});

test('viewer quality helpers preserve all cross_arm position sources and diagnostic readouts', () => {
  const summary = {mode: 'poster', reconstruction_backend: 'poster_vio'};
  assert.equal(frameQuality({constraint: 'imu', position_source: 'cross_arm'}, summary), 'cross_arm');
  assert.equal(frameQuality({constraint: 'full', position_source: 'visual_and_cross_arm'}, summary), 'visual_and_cross_arm');
  assert.equal(frameQuality({constraint: 'imu', position_source: 'poster_and_cross_arm'}, summary), 'poster_and_cross_arm');
  assert.equal(
    frameQuality({constraint: 'full', position_source: 'visual_and_poster_and_cross_arm'}, summary),
    'visual_and_poster_and_cross_arm',
  );
  const readout = formatFrameDiagnostics({
    constraint: 'imu',
    position_source: 'cross_arm',
    quality_tier: 'medium',
    natural_front_count: 0,
    natural_rear_count: 14,
    natural_spatial_spread: 0.43,
    position_support_gap_s: 0.35,
  }, summary);
  assert.ok(readout.includes('跨手支持'));
  assert.ok(readout.includes('置信 中'));
  assert.ok(readout.includes('自然点 后14'));
  assert.ok(readout.includes('分布 0.43'));
  assert.ok(readout.includes('间隔 0.35s'));
  // Legacy frame without diagnostic columns degrades cleanly.
  assert.equal(formatFrameDiagnostics({constraint: 'imu', position_source: 'poster'}, summary), '海报');
});
