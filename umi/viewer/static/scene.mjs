import {clamp, niceStep, rotateQuaternion, nearestIndex} from './math.mjs';

const COLORS = {flange: '#8ee3bf', camera: '#91b7f4', imu: '#d9b67b'};
const AXES = [['X', '#e29a87'], ['Y', '#97dba7'], ['Z', '#96bff0']];
const add = (a, b) => a.map((v, i) => v + b[i]);

// A small Z-up perspective renderer: no remote assets, WebGL or build step required.
export class TrajectoryScene {
  constructor(canvas, onPick) {
    this.canvas = canvas; this.ctx = canvas.getContext('2d'); this.onPick = onPick;
    this.recording = null; this.track = 'flange'; this.index = 0; this.pose = true; this.overlay = false;
    this.map = null; this.showMap = true; this.keyframes = true; this.showMapAxes = true; this.showWorldAxes = true; this.showPoster = true;
    this.vioViz = null; this.vioTagById = new Map(); this.showRays = true; this.showLandmarks = true; this.showCulled = true;
    this.azimuth = -1.0; this.elevation = .55; this.zoom = 1; this.pan = [0, 0]; this.center = [0, 0, 0]; this.span = 1; this.floor = -.15;
    new ResizeObserver(() => this.draw()).observe(canvas);
    canvas.addEventListener('contextmenu', e => e.preventDefault());
    canvas.addEventListener('wheel', e => { e.preventDefault(); this.zoom = clamp(this.zoom * Math.exp(-e.deltaY * .001), .15, 12); this.draw(); }, {passive: false});
    canvas.addEventListener('pointerdown', e => {
      canvas.setPointerCapture(e.pointerId);
      this.drag = {x: e.clientX, y: e.clientY, startX: e.clientX, startY: e.clientY, pan: e.button === 2 || e.shiftKey, moved: false};
    });
    canvas.addEventListener('pointermove', e => {
      if (!this.drag) return;
      const dx = e.clientX - this.drag.x, dy = e.clientY - this.drag.y;
      this.drag.moved ||= Math.hypot(e.clientX - this.drag.startX, e.clientY - this.drag.startY) > 4;
      if (this.drag.pan) { this.pan[0] += dx; this.pan[1] += dy; }
      else { this.azimuth -= dx * .008; this.elevation = clamp(this.elevation + dy * .006, -1.5, 1.55); }
      this.drag.x = e.clientX; this.drag.y = e.clientY; this.draw();
    });
    canvas.addEventListener('pointerup', e => {
      if (this.drag && !this.drag.moved && e.button === 0) this.pick(e);
      this.drag = null;
    });
    canvas.addEventListener('pointercancel', () => { this.drag = null; });
    canvas.addEventListener('dblclick', () => this.view('home'));
  }
  load(recording, track = 'flange') {
    this.recording = recording; this.track = track; this.index = 0; this.map = null;
    this.vioViz = null; this.vioTagById = new Map();
    this.view('home');
  }
  setMap(map) { this.map = map; this.fit(); this.draw(); }
  setVioViz(viz) {
    this.vioViz = viz?.available ? viz : null;
    this.vioTagById = new Map((this.vioViz?.poster_tags || []).map(tag => [tag.id, tag]));
    this.draw();
  }
  activeVioObservations(time = null) {
    if (!this.vioViz || !this.recording?.times?.length) {
      return {activeTagIds: new Set(), posterByArm: {}, crossPairs: []};
    }
    const idx = clamp(this.index, 0, this.recording.times.length - 1);
    const t = time ?? this.recording.times[idx];
    const windowS = this.vioViz.ray_window_s || .065;
    const activeTagIds = new Set();
    const posterByArm = {};
    for (const [arm, armViz] of Object.entries(this.vioViz.arms || {})) {
      const epochs = armViz.poster_epochs || [];
      if (!epochs.length) continue;
      const times = armViz._epochTimes || (armViz._epochTimes = epochs.map(e => e[0]));
      const near = nearestIndex(times, t);
      if (Math.abs(times[near] - t) <= windowS) {
        const ids = epochs[near][1] || [];
        posterByArm[arm] = ids;
        for (const id of ids) activeTagIds.add(id);
      }
    }
    const crossPairs = [];
    const crossEpochs = this.vioViz.cross_base_epochs || [];
    if (crossEpochs.length) {
      const bestByPair = new Map();
      for (const [epTime, observer, owner] of crossEpochs) {
        const dt = Math.abs(epTime - t);
        if (dt <= windowS) {
          const key = `${observer}->${owner}`;
          const prev = bestByPair.get(key);
          if (!prev || dt < prev.dt) bestByPair.set(key, {dt, observer, owner});
        }
      }
      for (const {observer, owner} of bestByPair.values()) crossPairs.push([observer, owner]);
    }
    return {activeTagIds, posterByArm, crossPairs};
  }
  armBodyTracks(arm) {
    if (!this.recording) return null;
    if (!this.recording.primary_arm || arm === this.recording.primary_arm) {
      return this.recording.tracks;
    }
    if (this.recording.companion?.arm === arm) {
      return this.recording.companion_tracks;
    }
    return null;
  }
  get rawMap() { return this.showMap && this.map?.coordinates === 'map'; }
  posterBoard() {
    return this.showPoster && !this.rawMap ? (this.recording?.poster_board || null) : null;
  }
  fit() {
    const map = this.showMap ? this.map : null;
    const p = this.rawMap ? [] : [...this.recording.tracks[this.track].position];
    if (!this.rawMap && this.recording.companion_tracks?.[this.track]) p.push(...this.recording.companion_tracks[this.track].position);
    const board = this.posterBoard();
    if (board) p.push(...board.corners);
    if (map) {
      if (map.bounds) p.push(...map.bounds);
      p.push(...map.keyframes.map(frame => frame.position));
      if (this.showMapAxes) p.push(this.mapAxes().origin);
    }
    if (this.showWorldAxes && !this.rawMap) p.push([0, 0, 0]);
    if (!p.length) p.push([0, 0, 0]);
    const min = [0, 1, 2].map(k => p.reduce((min, v) => Math.min(min, v[k]), Infinity));
    const max = [0, 1, 2].map(k => p.reduce((max, v) => Math.max(max, v[k]), -Infinity));
    // 用数据范围确定轴长，再把轴端点纳入取景，避免下方的轴被画布裁掉。
    this.axisSpan = Math.max(...min.map((v, k) => max[k] - v), .08);
    for (const frame of [this.showWorldAxes && this.worldAxes(), this.showMapAxes && this.mapAxes()]) {
      if (!frame) continue;
      for (const {end} of frame.axes) for (let k = 0; k < 3; k++) {
        min[k] = Math.min(min[k], end[k]); max[k] = Math.max(max[k], end[k]);
      }
    }
    this.center = min.map((v, k) => (v + max[k]) / 2);
    this.span = Math.max(...min.map((v, k) => max[k] - v), .08); this.floor = min[2] - this.span * .12;
    this.pan = [0, 0]; this.zoom = 1;
  }
  view(name) {
    if (name === 'home' && this.recording) this.fit();
    const views = {home: [-1.0, .55], top: [-Math.PI / 2, Math.PI / 2 - .001], front: [-Math.PI / 2, 0], side: [0, 0]};
    [this.azimuth, this.elevation] = views[name] || views.home;
    this.pan = [0, 0]; this.zoom = 1; this.draw();
  }
  project(point) {
    const p = point.map((v, k) => v - this.center[k]);
    const ca = Math.cos(this.azimuth), sa = Math.sin(this.azimuth), ce = Math.cos(this.elevation), se = Math.sin(this.elevation);
    const x = -sa * p[0] + ca * p[1];
    const y = -se * ca * p[0] - se * sa * p[1] + ce * p[2];
    const depth = ce * ca * p[0] + ce * sa * p[1] + se * p[2];
    const distance = this.span * 3.5;
    const scale = Math.min(this.width, this.height) * .72 / this.span * this.zoom * distance / Math.max(distance - depth, this.span * .1);
    return [this.width / 2 + x * scale + this.pan[0], this.height / 2 - y * scale + this.pan[1], depth];
  }
  line(a, b, color, width = 1) {
    const ctx = this.ctx, x = this.project(a), y = this.project(b);
    ctx.beginPath(); ctx.moveTo(x[0], x[1]); ctx.lineTo(y[0], y[1]); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
  }
  path(points, end, color, width, dashed = false) {
    const ctx = this.ctx; ctx.beginPath();
    const stride = Math.max(1, Math.ceil(points.length / 6000));
    for (let i = 0; i <= end; i += stride) { const p = this.project(points[i]); if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]); }
    const last = this.project(points[end]); ctx.lineTo(last[0], last[1]);
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    ctx.setLineDash(dashed ? [3, 5] : []); ctx.stroke(); ctx.setLineDash([]);
  }
  grid() {
    const step = niceStep(this.span / 5), half = step * 5;
    const cx = Math.round(this.center[0] / step) * step, cy = Math.round(this.center[1] / step) * step;
    for (let i = -5; i <= 5; i++) {
      const color = i === 0 ? '#3b56544d' : '#36504c35';
      this.line([cx + i * step, cy - half, this.floor], [cx + i * step, cy + half, this.floor], color);
      this.line([cx - half, cy + i * step, this.floor], [cx + half, cy + i * step, this.floor], color);
    }
    this.ctx.font = '9px ui-monospace,monospace'; this.ctx.fillStyle = '#5f8175';
    for (let i = -2; i <= 2; i++) {
      const point = this.project([cx + i * step, cy - half * .6, this.floor]);
      this.ctx.fillText((cx + i * step).toFixed(step < .1 ? 2 : 1), point[0], point[1] + 10);
    }
  }
  triad() {
    const ctx = this.ctx, origin = [this.width - 38, this.height - 40];
    const center = this.project(this.center);
    for (const [axis, color, offset] of [['X', '#d38c80', [1, 0, 0]], ['Y', '#8bd4a1', [0, 1, 0]], ['Z', '#8ab4e0', [0, 0, 1]]]) {
      const p = this.project(add(this.center, offset.map(v => v * this.span * .12)));
      const dx = p[0] - center[0], dy = p[1] - center[1];
      const length = Math.hypot(dx, dy) || 1;
      const x = origin[0] + dx / length * 22, y = origin[1] + dy / length * 22;
      ctx.beginPath(); ctx.moveTo(...origin); ctx.lineTo(x, y); ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.stroke();
      ctx.fillStyle = color; ctx.font = '9px monospace'; ctx.fillText(axis, x + 3, y + 3);
    }
    ctx.fillStyle = '#8ca6a0'; ctx.font = '9px sans-serif';
    ctx.fillText(this.rawMap ? '地图方向' : '世界方向', origin[0] - 18, origin[1] + 30);
  }
  mapAxes() {
    if (!this.showMap || !this.map) return null;
    const aligned = this.map.coordinates === 'trajectory';
    const {scale, rotation, translation} = aligned ? this.map.alignment
      : {scale: 1, rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], translation: [0, 0, 0]};
    // 地图点已经变换到展示坐标；原点和方向也必须用同一 Sim(3)，不能直接画世界轴。
    const length = niceStep((this.axisSpan ?? this.span) * .2 / scale);
    return {name: 'map', originLabel: `O_map${this.map.index}`, unit: '地图单位',
      origin: translation, length, axes: AXES.map(([name, color], axis) => ({name, color,
      end: translation.map((value, row) => value + rotation[row][axis] * scale * length)}))};
  }
  worldAxes() {
    if (!this.recording || this.rawMap) return null;
    const length = niceStep((this.axisSpan ?? this.span) * .15);
    return {name: 'world', originLabel: 'O_world', unit: 'm', origin: [0, 0, 0], length,
      axes: AXES.map(([name, color], axis) => ({name, color, end: [0, 1, 2].map(k => k === axis ? length : 0)}))};
  }
  drawAxes(frame) {
    if (!frame) return;
    const ctx = this.ctx, origin = this.project(frame.origin), world = frame.name === 'world';
    ctx.save(); ctx.font = '11px ui-monospace,monospace';
    const label = (text, x, y, color) => {
      ctx.lineWidth = 3; ctx.strokeStyle = '#142023'; ctx.strokeText(text, x, y);
      ctx.fillStyle = color; ctx.fillText(text, x, y);
    };
    for (const axis of frame.axes) {
      ctx.setLineDash(world ? [6, 4] : []);
      this.line(frame.origin, axis.end, axis.color, 2.2);
      ctx.setLineDash([]);
      const end = this.project(axis.end), dx = end[0] - origin[0], dy = end[1] - origin[1];
      const length = Math.hypot(dx, dy);
      if (length > 8) {
        const ux = dx / length, uy = dy / length;
        ctx.beginPath(); ctx.moveTo(end[0], end[1]);
        ctx.lineTo(end[0] - 8*ux + 3*uy, end[1] - 8*uy - 3*ux);
        ctx.lineTo(end[0] - 8*ux - 3*uy, end[1] - 8*uy + 3*ux);
        ctx.closePath(); ctx.fillStyle = axis.color; ctx.fill();
      }
      label(`${axis.name}_${frame.name}`, end[0] + 5, end[1] + (world ? 14 : -5), axis.color);
    }
    ctx.beginPath(); ctx.arc(origin[0], origin[1], 3, 0, Math.PI * 2); ctx.fillStyle = '#edf7f2'; ctx.fill();
    label(`${frame.originLabel} · 轴长 ${frame.length} ${frame.unit}`, origin[0] + 7, origin[1] + (world ? -18 : 16), '#c9dcd3');
    ctx.restore();
  }
  drawPoster(activeTagIds = null) {
    const board = this.posterBoard();
    if (!board) return;
    const ctx = this.ctx, projected = board.corners.map(c => this.project(c));
    ctx.save();
    ctx.beginPath();
    projected.forEach(([x, y], i) => { if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
    ctx.closePath();
    ctx.fillStyle = '#91b7f414';
    ctx.fill();
    ctx.strokeStyle = '#91b7f480';
    ctx.lineWidth = 1.3;
    ctx.stroke();

    if (this.vioViz?.poster_tags?.length) {
      for (const tag of this.vioViz.poster_tags) {
        const active = Boolean(this.showRays && activeTagIds?.has(tag.id));
        const pts = tag.corners.map(c => this.project(c));
        ctx.beginPath();
        pts.forEach(([x, y], i) => { if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
        ctx.closePath();
        if (active) {
          ctx.fillStyle = '#f5c86b36';
          ctx.fill();
          ctx.strokeStyle = '#f5c86be6';
          ctx.lineWidth = 1.5;
          ctx.stroke();
        } else if (tag.observed) {
          ctx.fillStyle = '#91b7f40f';
          ctx.fill();
          ctx.strokeStyle = '#91b7f44c';
          ctx.lineWidth = .85;
          ctx.stroke();
        } else {
          ctx.strokeStyle = '#91b7f41e';
          ctx.lineWidth = .65;
          ctx.stroke();
        }
      }
    }

    const edges = [[0, 1], [1, 2], [2, 3], [3, 0]];
    const topEdge = edges.reduce((best, edge) => (
      board.corners[edge[0]][2] + board.corners[edge[1]][2]
      > board.corners[best[0]][2] + board.corners[best[1]][2] ? edge : best
    ), edges[0]);
    this.line(board.corners[topEdge[0]], board.corners[topEdge[1]], '#91b7f4d0', 2.2);
    const c = board.center, tick = Math.min(.18, this.span * .12);
    const edgeX = [0, 1, 2].map(k => (board.corners[1][k] - board.corners[0][k]) * .04);
    const edgeY = [0, 1, 2].map(k => (board.corners[3][k] - board.corners[0][k]) * .04);
    this.line(c.map((v, k) => v - edgeX[k]), add(c, edgeX), '#91b7f490', 1.1);
    this.line(c.map((v, k) => v - edgeY[k]), add(c, edgeY), '#91b7f490', 1.1);
    this.line(c, add(c, board.normal.map(v => v * tick)), '#91b7f4b0', 1.6);
    const topPoint = [0, 1, 2].map(k => (board.corners[topEdge[0]][k] + board.corners[topEdge[1]][k]) * .5);
    const topMid = this.project(topPoint);
    ctx.font = '10px ui-monospace,monospace';
    ctx.lineWidth = 3; ctx.strokeStyle = '#142023';
    const label = `海报 ${board.size_m[0]}×${board.size_m[1]}m`;
    ctx.strokeText(label, topMid[0] + 6, topMid[1] - 6);
    ctx.fillStyle = '#91b7f4d8';
    ctx.fillText(label, topMid[0] + 6, topMid[1] - 6);
    ctx.restore();
  }
  drawVioLandmarks() {
    if (!this.vioViz || this.rawMap) return;
    const ctx = this.ctx, lm = this.vioViz.landmarks;
    if (!lm) return;
    if (this.showLandmarks && lm.retained?.length) {
      ctx.fillStyle = '#8ee3bfa8';
      for (const point of lm.retained) {
        const p = this.project(point);
        if (p[2] < this.span * 3.4 && p[0] >= 0 && p[0] <= this.width && p[1] >= 0 && p[1] <= this.height) {
          ctx.fillRect(p[0] - 1, p[1] - 1, 2.1, 2.1);
        }
      }
    }
    if (this.showCulled && lm.culled?.length) {
      ctx.save();
      ctx.strokeStyle = '#ef6b6be6';
      ctx.lineWidth = 1.25;
      for (const point of lm.culled) {
        const p = this.project(point);
        if (p[2] < this.span * 3.4 && p[0] >= 0 && p[0] <= this.width && p[1] >= 0 && p[1] <= this.height) {
          ctx.beginPath();
          ctx.moveTo(p[0] - 2.3, p[1] - 2.3); ctx.lineTo(p[0] + 2.3, p[1] + 2.3);
          ctx.moveTo(p[0] + 2.3, p[1] - 2.3); ctx.lineTo(p[0] - 2.3, p[1] + 2.3);
          ctx.stroke();
        }
      }
      ctx.restore();
    }
  }
  drawVioRays(index, activeObs) {
    if (!this.vioViz || !this.showRays || !this.recording || this.rawMap) return;
    const ctx = this.ctx;
    ctx.save();
    // 1. Rear lens -> active poster tag centers
    for (const [arm, ids] of Object.entries(activeObs.posterByArm)) {
      if (!ids?.length) continue;
      const body = this.armBodyTracks(arm);
      const imuTrack = body?.imu;
      const fallbackTrack = body?.[this.track];
      const armViz = this.vioViz.arms?.[arm];
      let origin = null;
      if (imuTrack?.position?.[index] && imuTrack?.quaternion?.[index]) {
        const off = armViz?.rear_offset_imu_m || [0, 0, 0];
        origin = add(imuTrack.position[index], rotateQuaternion(off, imuTrack.quaternion[index]));
      } else if (fallbackTrack?.position?.[index]) {
        origin = fallbackTrack.position[index];
      }
      if (!origin) continue;
      const rayColor = arm === this.recording.companion?.arm ? '#f2a85578' : '#f5c86b78';
      for (const id of ids) {
        const tag = this.vioTagById.get(id);
        if (tag) this.line(origin, tag.center, rayColor, 1.0);
      }
      const o2d = this.project(origin);
      ctx.beginPath(); ctx.arc(o2d[0], o2d[1], 2.6, 0, Math.PI * 2);
      ctx.fillStyle = '#f5c86be0'; ctx.fill();
    }

    // 2. Mounted 3D wrist base_tags + front lens -> cross-arm base_tag corner rays
    const activeOwners = new Set(activeObs.crossPairs.map(([, owner]) => owner));
    const ownerWorldCorners = {};
    for (const [arm, armViz] of Object.entries(this.vioViz.arms || {})) {
      const bt = armViz.base_tag;
      const imuTrack = this.armBodyTracks(arm)?.imu;
      if (!bt?.corners_imu_m || !imuTrack?.position?.[index] || !imuTrack?.quaternion?.[index]) continue;
      const pos = imuTrack.position[index], quat = imuTrack.quaternion[index];
      const corners = bt.corners_imu_m.map(c => add(pos, rotateQuaternion(c, quat)));
      ownerWorldCorners[arm] = corners;
      const isHit = activeOwners.has(arm);
      const proj = corners.map(c => this.project(c));
      ctx.beginPath();
      proj.forEach(([x, y], i) => { if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
      ctx.closePath();
      ctx.fillStyle = isHit ? '#5ad8e645' : '#5ad8e618';
      ctx.fill();
      ctx.strokeStyle = isHit ? '#5ad8e6f2' : '#5ad8e666';
      ctx.lineWidth = isHit ? 1.8 : 1.0;
      ctx.stroke();
    }

    for (const [observer, owner] of activeObs.crossPairs) {
      const corners = ownerWorldCorners[owner];
      const obsBody = this.armBodyTracks(observer);
      const obsOrigin = obsBody?.camera?.position?.[index] || obsBody?.imu?.position?.[index] || obsBody?.[this.track]?.position?.[index];
      if (!corners || !obsOrigin) continue;
      for (const corner of corners) {
        this.line(obsOrigin, corner, '#5ad8e6cc', 1.25);
      }
    }
    ctx.restore();
  }
  drawMap() {
    if (!this.showMap || !this.map) return;
    const ctx = this.ctx;
    ctx.fillStyle = '#a1c4bb94';
    for (const point of this.map.points) {
      const p = this.project(point);
      if (p[2] < this.span * 3.4 && p[0] >= 0 && p[0] <= this.width && p[1] >= 0 && p[1] <= this.height) ctx.fillRect(p[0], p[1], 1.7, 1.7);
    }
    if (!this.keyframes) return;
    const size = this.span * .012;
    for (const frame of this.map.keyframes) {
      const p = frame.position;
      const corners = [[-1, -.7, 1.4], [1, -.7, 1.4], [1, .7, 1.4], [-1, .7, 1.4]]
        .map(v => add(p, rotateQuaternion(v.map(x => x * size), frame.quaternion)));
      for (let i = 0; i < 4; i++) {
        this.line(p, corners[i], '#91b7f479', .7);
        this.line(corners[i], corners[(i+1)%4], '#91b7f479', .7);
      }
    }
  }
  draw() {
    const box = this.canvas.getBoundingClientRect(); if (!box.width || !box.height) return;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    if (this.canvas.width !== Math.round(box.width * dpr) || this.canvas.height !== Math.round(box.height * dpr)) {
      this.canvas.width = Math.round(box.width * dpr); this.canvas.height = Math.round(box.height * dpr);
    }
    this.width = box.width; this.height = box.height;
    const ctx = this.ctx; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, this.width, this.height);
    this.grid();
    const activeObs = this.vioViz && !this.rawMap ? this.activeVioObservations() : null;
    this.drawPoster(activeObs?.activeTagIds);
    this.drawMap();
    this.drawVioLandmarks();
    if (this.recording && !this.rawMap) {
      const track = this.recording.tracks[this.track], position = track.position, index = clamp(this.index, 0, position.length - 1);
      if (activeObs) this.drawVioRays(index, activeObs);
      if (this.overlay) for (const [name, other] of Object.entries(this.recording.tracks)) if (name !== this.track) this.path(other.position, other.position.length - 1, COLORS[name] + '70', 1, true);
      const companion = this.recording.companion_tracks?.[this.track];
      const primaryColor = companion ? '#8ee3bf' : COLORS[this.track];
      this.path(position, position.length - 1, primaryColor + '70', 1.5);
      this.path(position, index, primaryColor, 2.2);
      if (companion) {
        this.path(companion.position, companion.position.length - 1, '#f0bb7370', 1.5);
        this.path(companion.position, index, '#f0bb73', 2.2);
        const point = companion.position[index], screen = this.project(point);
        ctx.beginPath(); ctx.arc(screen[0], screen[1], 5, 0, Math.PI*2); ctx.fillStyle = '#f0bb73'; ctx.fill();
        if (this.pose) for (const [vector, color] of [[[this.span*.12, 0, 0], '#e29a87'], [[0, this.span*.12, 0], '#97dba7'], [[0, 0, this.span*.12], '#96bff0']]) {
          this.line(point, add(point, rotateQuaternion(vector, companion.quaternion[index])), color, 2);
        }
      }
      const first = this.project(position[0]); ctx.beginPath(); ctx.arc(first[0], first[1], 3, 0, Math.PI * 2); ctx.fillStyle = '#658c7b'; ctx.fill();
      if (this.pose) {
        const axis = this.span * .12, q = track.quaternion[index];
        for (const [vector, color] of [[[axis, 0, 0], '#e29a87'], [[0, axis, 0], '#97dba7'], [[0, 0, axis], '#96bff0']]) this.line(position[index], add(position[index], rotateQuaternion(vector, q)), color, 2);
      }
      const current = this.project(position[index]);
      ctx.beginPath(); ctx.arc(current[0], current[1], 9, 0, Math.PI * 2); ctx.fillStyle = '#e4fff018'; ctx.fill();
      ctx.beginPath(); ctx.arc(current[0], current[1], 4, 0, Math.PI * 2); ctx.fillStyle = '#f0fff6'; ctx.shadowColor = '#8ee3bf'; ctx.shadowBlur = 13; ctx.fill(); ctx.shadowBlur = 0;
    }
    if (this.showWorldAxes) this.drawAxes(this.worldAxes());
    if (this.showMapAxes) this.drawAxes(this.mapAxes());
    this.triad();
  }
  pick(event) {
    if (!this.recording) return;
    const box = this.canvas.getBoundingClientRect(), x = event.clientX - box.left, y = event.clientY - box.top;
    let best = Infinity, index = 0;
    const candidates = this.rawMap ? this.map.keyframes.map(frame => [frame.position, nearestIndex(this.recording.times, frame.time)])
      : this.recording.tracks[this.track].position.map((point, i) => [point, i]);
    candidates.forEach(([point, i]) => { const p = this.project(point); const distance = Math.hypot(p[0] - x, p[1] - y); if (distance < best) { best = distance; index = i; } });
    if (best < 24) this.onPick(index);
  }
}
