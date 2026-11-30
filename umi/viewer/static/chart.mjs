import {clamp} from './math.mjs';

export function seriesBounds(values, companionValues = null, {zeroBase = true} = {}) {
  const finite = [];
  for (const series of [values, companionValues]) {
    if (!series) continue;
    for (const v of series) if (Number.isFinite(v)) finite.push(v);
  }
  if (!finite.length) return zeroBase ? {min: 0, max: .5} : {min: -1, max: 1};
  if (zeroBase) {
    let max = .02;
    for (const v of finite) if (v > max) max = v;
    return {min: 0, max: max * 1.15};
  }
  let lo = finite[0], hi = finite[0];
  for (const v of finite) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const span = Math.max(hi - lo, Math.abs(hi) * .05, .02);
  const pad = span * .12;
  return {min: lo - pad, max: hi + pad};
}

export function validSegments(times, values, stride = 1) {
  const segments = [];
  let current = [];
  for (let i = 0; i < times.length; i++) {
    const v = values?.[i];
    if (!Number.isFinite(v)) {
      if (current.length) { segments.push(current); current = []; }
      continue;
    }
    const nextValid = i + 1 < times.length && Number.isFinite(values?.[i + 1]);
    if (!current.length || i % stride === 0 || !nextValid || i === times.length - 1) current.push(i);
  }
  if (current.length) segments.push(current);
  return segments;
}

export class SpeedChart {
  constructor(canvas, onTime) {
    this.canvas = canvas; this.ctx = canvas.getContext('2d'); this.index = 0;
    this.options = {zeroBase: true, unit: 'm/s', decimals: 2};
    new ResizeObserver(() => this.draw()).observe(canvas);
    canvas.addEventListener('pointerdown', event => {
      if (!this.times) return;
      const box = canvas.getBoundingClientRect();
      onTime(this.times[0] + clamp((event.clientX - box.left - 45) / (box.width - 64), 0, 1) * (this.times.at(-1) - this.times[0]));
    });
  }
  load(times, values, companionValues = null, options = {}) {
    this.times = times;
    this.values = values;
    this.companionValues = companionValues;
    this.options = {zeroBase: true, unit: 'm/s', decimals: 2, ...options};
    this.draw();
  }
  draw() {
    const box = this.canvas.getBoundingClientRect(); if (!box.width || !box.height) return;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(box.width * dpr); this.canvas.height = Math.round(box.height * dpr);
    const ctx = this.ctx; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const w = box.width, h = box.height, left = 45, right = w - 19, top = 17, bottom = h - 25;
    const {zeroBase, decimals} = this.options;
    const {min, max} = seriesBounds(this.values, this.companionValues, {zeroBase});
    const spanY = Math.max(max - min, 1e-6);
    const sy = value => bottom - (value - min) / spanY * (bottom - top);
    ctx.font = '9px ui-monospace,monospace'; ctx.fillStyle = '#657e78'; ctx.lineWidth = 1;
    for (let n = 0; n <= 2; n++) {
      const val = min + spanY * n / 2, y = sy(val);
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.strokeStyle = '#2e424030'; ctx.stroke();
      ctx.fillText(val.toFixed(decimals), 6, y + 3);
    }
    if (min < 0 && max > 0) {
      const y0 = sy(0);
      ctx.beginPath(); ctx.moveTo(left, y0); ctx.lineTo(right, y0);
      ctx.strokeStyle = '#657e7866'; ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([]);
    }
    if (!this.times || !this.times.length) return;
    const duration = this.times.at(-1) - this.times[0] || 1e-6;
    const sx = time => left + (time - this.times[0]) / duration * (right - left);
    for (let n = 0; n <= 5; n++) ctx.fillText((this.times[0] + duration * n / 5).toFixed(1) + 's', left + (right - left) * n / 5 - 10, h - 8);
    const stride = Math.max(1, Math.ceil(this.times.length / 2000));
    const drawSeries = (values, color, fill = false) => {
      for (const seg of validSegments(this.times, values, stride)) {
        if (seg.length === 1) {
          const idx = seg[0];
          ctx.beginPath(); ctx.arc(sx(this.times[idx]), sy(values[idx]), 2, 0, Math.PI * 2);
          ctx.fillStyle = color; ctx.fill();
          continue;
        }
        ctx.beginPath();
        seg.forEach((idx, pos) => {
          const x = sx(this.times[idx]), y = sy(values[idx]);
          if (pos === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        if (fill) {
          ctx.save();
          ctx.lineTo(sx(this.times[seg.at(-1)]), bottom);
          ctx.lineTo(sx(this.times[seg[0]]), bottom);
          ctx.closePath();
          const gradient = ctx.createLinearGradient(0, top, 0, bottom);
          gradient.addColorStop(0, '#8ee3bf25'); gradient.addColorStop(1, '#8ee3bf00');
          ctx.fillStyle = gradient; ctx.fill();
          ctx.restore();
          ctx.beginPath();
          seg.forEach((idx, pos) => {
            const x = sx(this.times[idx]), y = sy(values[idx]);
            if (pos === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          });
        }
        ctx.strokeStyle = color; ctx.lineWidth = 1.3; ctx.stroke();
      }
    };
    drawSeries(this.values, '#86c6ac', zeroBase);
    if (this.companionValues) drawSeries(this.companionValues, '#f0bb73', false);
    const curIdx = clamp(this.index, 0, this.times.length - 1);
    const x = sx(this.times[curIdx]);
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom);
    ctx.strokeStyle = '#b7edcf70'; ctx.setLineDash([2, 3]); ctx.stroke(); ctx.setLineDash([]);
    const pv = this.values?.[curIdx];
    if (Number.isFinite(pv)) {
      ctx.beginPath(); ctx.arc(x, sy(pv), 3.5, 0, Math.PI * 2); ctx.fillStyle = '#d3f5e4'; ctx.fill();
    }
    const cv = this.companionValues?.[curIdx];
    if (Number.isFinite(cv)) {
      ctx.beginPath(); ctx.arc(x, sy(cv), 3.2, 0, Math.PI * 2); ctx.fillStyle = '#f0bb73'; ctx.fill();
    }
  }
}
