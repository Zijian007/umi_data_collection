import { nearestIndex, formatTime } from './math.mjs';
import { TrajectoryScene } from './scene.mjs';
import { SpeedChart } from './chart.mjs';
import { createPlayback } from './playback.mjs';
import { api, apiPost, createLibrary, recordingLabel } from './library.mjs';
import { formatTagDistance, interpolatedTagDistance, tagDistanceReadout } from './measurements.mjs';
import { QualityTimeline, formatFrameDiagnostics, frameQuality, qualityLabels } from './quality.mjs';

const $ = id => document.getElementById(id);
const launch = new URLSearchParams(location.search);
if (launch.get('embed') === '1') document.body.classList.add('embedded-mode');
if (launch.get('task')) $('search').value = launch.get('task');
const state = { recording: null, maps: [], track: 'flange', chartMode: 'speed', load: 0 };
const playback = createPlayback($, { renderFrame, message });
const library = createLibrary({
  search: $('search'), list: $('recording-list'), count: $('record-count'), root: $('root-path'),
  refreshButton: $('refresh'), filters: $('library-filters'), onSelect: load, onError: text => message(text, true),
});
const seekTime = time => {
  if (state.recording) playback.seek(nearestIndex(state.recording.times, time));
};
const qualityTimeline = new QualityTimeline($('quality-timeline'), seekTime);
const scene = new TrajectoryScene($('trajectory-canvas'), index => playback.seek(index));
const chart = new SpeedChart($('speed-canvas'), seekTime);
const qualityColors = {
  visual: '#8ee3bf', natural: '#8ee3bf', map: '#8ee3bf',
  visual_and_poster: '#92d8d9', visual_and_poster_and_cross_arm: '#8fd5e5',
  visual_and_cross_arm: '#8dcbb9', poster_and_cross_arm: '#9cb0f2',
  poster: '#91b7f4', cross_arm: '#b79cf2', rot: '#d9b67b', imu: '#e29a87', unknown: '#849597'
};

function message(text = '', error = false) {
  $('message').textContent = text; $('message').className = `message${error ? ' error' : ''}`; $('message').hidden = !text;
}
function renderDualHandSummary(recording) {
  const root = $('dual-hand-summary');
  if (!recording.companion) { root.hidden = true; return; }
  const duration = recording.times.at(-1) - recording.times[0];
  const tracks = {
    [recording.primary_arm]: recording.tracks.flange,
    [recording.companion.arm]: recording.companion_tracks?.flange,
  };
  for (const arm of ['left', 'right']) {
    const card = root.querySelector(`[data-hand-summary="${arm}"]`);
    const track = tracks[arm];
    card.hidden = !track;
    if (!track) continue;
    card.querySelector('[data-hand-time]').textContent = `${duration.toFixed(2)} s`;
    card.querySelector('[data-hand-path]').textContent = `${track.path_length.toFixed(3)} m`;
  }
  root.hidden = false;
}
function renderExclusionState(recording) {
  const badge = $('excluded-badge');
  const button = $('exclude-toggle');
  if (!recording || !recording.excludable) {
    badge.hidden = true;
    button.hidden = true;
    return;
  }
  const excluded = Boolean(recording.excluded);
  badge.hidden = !excluded;
  button.hidden = false;
  button.disabled = false;
  button.classList.toggle('is-excluded', excluded);
  button.textContent = excluded ? '恢复' : '排除';
  button.title = excluded
    ? '恢复为有效 take：重新参与后续 umi-solve 与 umi-export'
    : '标记为废片（软排除）：保留原片和结果，后续 umi-solve / umi-export 将自动跳过，随时可恢复';
}
async function toggleExclusion() {
  const recording = state.recording;
  if (!recording || !recording.excludable) return;
  const button = $('exclude-toggle');
  const nextExcluded = !Boolean(recording.excluded);
  button.disabled = true;
  try {
    const result = await apiPost(`/api/recordings/${recording.id}/exclusion`, { excluded: nextExcluded });
    if (state.recording !== recording) return;
    Object.assign(recording, result);
    renderExclusionState(recording);
    library.updateEntry(recording.id, result);
    if (window.parent !== window) {
      window.parent.postMessage({ type: 'umi-viewer-exclusion-changed', recordingId: recording.id, excluded: nextExcluded }, location.origin);
    }
    message(nextExcluded
      ? '已排除（软排除）：后续 umi-solve / umi-export 将自动跳过，随时可点「恢复」。'
      : '已恢复：该 take 将重新参与后续 umi-solve 与 umi-export。');
  } catch (error) {
    if (state.recording === recording) {
      button.disabled = false;
      message(`更新排除状态失败：${error.message}`, true);
    }
  }
}
async function load(id) {
  const request = ++state.load;
  playback.pause(); message('正在加载轨迹和视频…'); $('play').disabled = true;
  try {
    const recording = await api(`/api/recordings/${id}/playback`);
    if (request !== state.load) return;
    state.recording = recording;
    state.track = 'flange';
    const primaryLabel = recording.primary_arm === 'right' ? '右手' : '左手';
    $('video-title').textContent = recording.companion ? '双手视频' : '录像画面';
    $('video-hand-label').textContent = recording.primary_arm ? primaryLabel : '镜头';
    const paired = Boolean(recording.companion);
    $('inspector-grid').classList.toggle('paired-layout', paired);
    document.body.classList.toggle('paired-view', paired);
    $('primary-readout').hidden = !paired;
    $('video-fullscreen').textContent = paired ? '双路全屏' : '全屏';
    $('video-fullscreen').title = paired ? '全屏查看两路视频' : '全屏视频';
    qualityTimeline.load(recording);
    const summary = recording.summary, selection = summary.calibration_used || {};
    $('record-title').textContent = recordingLabel(recording.name); $('record-title').title = recording.name;
    $('record-meta').textContent = `${recording.name} · ${summary.scene?.frame_id || summary.mode || 'handheld'}`;
    $('status-badge').textContent = summary.scene?.scope === 'task_poster' ? '海报轨迹' : summary.mode === 'local' ? '仅局部排障（不导出）' : summary.status === 'ok' ? '求解成功' : summary.status === 'failed' ? '求解失败' : '已加载轨迹';
    $('status-badge').classList.toggle('failed', summary.status === 'failed');
    renderExclusionState(recording);
    $('stat-duration').replaceChildren(document.createTextNode((recording.times.at(-1) - recording.times[0]).toFixed(1)), unit(' s'));
    $('detail-serial').textContent = selection.serial || '未记录'; $('detail-calibration').textContent = selection.id || '未记录';
    if (recording.companion) {
      const other = recording.companion.summary.calibration_used || {};
      $('detail-serial').textContent = `L ${selection.serial} / R ${other.serial}`;
      $('detail-calibration').textContent = `L ${selection.id} / R ${other.id}`;
    }
    $('detail-rows').textContent = recording.times.length.toLocaleString();
    renderDualHandSummary(recording);
    $('timeline').max = recording.times.length - 1; $('timeline').disabled = false; $('play').disabled = false;
    $('total-time').textContent = formatTime(recording.times.at(-1) - recording.times[0]);
    $('scene-empty').hidden = true;
    for (const button of document.querySelectorAll('[data-track]')) { button.disabled = !recording.tracks[button.dataset.track]; button.classList.toggle('active', button.dataset.track === 'flange'); }
    scene.load(recording);
    playback.load(recording);
    updatePosterControls();
    setTrack('flange');
    library.setActive(recording.id);
    loadMaps(id, request);
    const url = new URL(location.href); url.searchParams.set('recording', id); history.replaceState(null, '', url);
    const warnings = [...recording.notes];
    if (summary.status === 'failed') warnings.unshift(`此结果被标记为失败：${summary.reason || '请查看本次记录'}。轨迹仅供排查。`);
    message(warnings.join(' '), summary.status === 'failed');
    document.body.dataset.loaded = 'true';
  } catch (error) {
    if (request === state.load) { message(`加载失败：${error.message}`, true); $('play').disabled = !state.recording; }
  }
}
function unit(text) { const element = document.createElement('small'); element.textContent = text; return element; }
function updatePosterControls() {
  const hasPoster = Boolean(state.recording?.poster_board);
  $('poster-control').hidden = !hasPoster;
  $('show-poster').disabled = !hasPoster;
  $('show-poster').checked = scene.showPoster;
  $('legend-poster').hidden = !hasPoster || !scene.showPoster || scene.rawMap;
  updateVioControls();
}
function updateVioControls() {
  const viz = scene.vioViz;
  const hasVio = Boolean(viz?.available);
  $('vio-group').hidden = !hasVio;
  $('show-vio-rays').checked = scene.showRays;
  $('show-vio-landmarks').checked = scene.showLandmarks;
  $('show-vio-culled').checked = scene.showCulled;
  const hasCross = Boolean(hasVio && ((viz.cross_base_epochs?.length > 0) || Object.values(viz.arms || {}).some(a => a.base_tag)));
  $('legend-vio-ray').hidden = !hasVio || !scene.showRays || scene.rawMap;
  $('legend-vio-cross').hidden = !hasVio || !scene.showRays || !hasCross || scene.rawMap;
  $('legend-vio-retained').hidden = !hasVio || !scene.showLandmarks || !viz?.landmarks?.retained?.length || scene.rawMap;
  $('legend-vio-culled').hidden = !hasVio || !scene.showCulled || !viz?.landmarks?.culled?.length || scene.rawMap;
}
function formatVioStatus(viz) {
  const tags = viz.poster_tags || [];
  const obsTags = tags.filter(t => t.observed).length;
  const lm = viz.landmarks || {};
  const parts = [];
  if (tags.length) parts.push(`海报标签 ${obsTags}/${tags.length}`);
  const srcNote = lm.source === 'optimized' ? '联合优化' : '三角化初值';
  parts.push(`自然路标 保留 ${(lm.retained_count ?? 0).toLocaleString()} / 剔除 ${(lm.culled_count ?? 0).toLocaleString()}（${srcNote}）`);
  const crossCount = viz.cross_base_epochs?.length || 0;
  if (crossCount > 0) parts.push(`跨手 base_tag ${crossCount} 处`);
  return parts.join(' · ');
}
async function loadPosterVioViz(id, request) {
  try {
    const viz = await api(`/api/recordings/${id}/poster_vio`);
    if (request !== state.load) return;
    if (viz?.available) {
      scene.setVioViz(viz);
      $('map-status').hidden = false;
      $('map-status').textContent = formatVioStatus(viz);
    } else {
      $('map-status').hidden = true;
      $('map-status').textContent = '';
    }
    updateMapLegend();
  } catch {
    if (request === state.load) {
      $('map-status').hidden = true;
      $('map-status').textContent = '';
      updateMapLegend();
    }
  }
}
async function loadMaps(id, request) {
  state.maps = [];
  $('map-select').replaceChildren();
  $('map-group').hidden = true;
  $('vio-group').hidden = true;
  for (const name of ['map-select', 'show-map', 'show-keyframes', 'show-map-axes']) $(name).disabled = true;
  $('axes-note').textContent = '世界轴：虚线 · 米';
  const summary = state.recording?.summary;
  if (summary?.reconstruction_backend === 'poster_vio') {
    $('map-status').hidden = false;
    $('map-status').textContent = '正在加载三维约束与自然路标…';
    updateMapLegend();
    await loadPosterVioViz(id, request);
    return;
  }
  if (summary?.mode === 'poster') {
    $('map-status').hidden = true;
    $('map-status').textContent = '';
    updateMapLegend();
    return;
  }
  $('map-status').hidden = false;
  $('map-status').textContent = '正在读取环境地图…';
  try {
    const mapResponse = await api(`/api/recordings/${id}/map`);
    if (request !== state.load) return;
    state.maps = mapResponse.maps;
    if (!state.maps.length) {
      $('map-status').textContent = mapResponse.note || '未保留地图，仍可查看轨迹。';
      updateMapLegend();
      return;
    }
    $('map-group').hidden = false;
    $('axes-note').textContent = '世界轴：虚线 · 米　地图轴：实线 · 地图单位';
    for (const [index, map] of state.maps.entries()) {
      const option = document.createElement('option'); option.value = index;
      option.textContent = map.label || `工作镜头 · 地图 ${map.index}`; $('map-select').append(option);
    }
    const preferred = state.maps.findIndex(map => map.coordinates === 'trajectory');
    $('map-select').value = Math.max(0, preferred);
    for (const name of ['map-select', 'show-map', 'show-keyframes', 'show-map-axes']) $(name).disabled = false;
    $('show-map').checked = true; scene.showMap = true;
    selectMap();
  } catch (error) {
    if (request === state.load) $('map-status').textContent = `地图未加载：${error.message}；轨迹仍可查看。`;
  }
}
function selectMap() {
  const map = state.maps[Number($('map-select').value)];
  if (!map) return;
  scene.setMap(map);
  const count = `${map.points.length.toLocaleString()} 点${map.point_count > map.points.length ? `（原始 ${map.point_count.toLocaleString()}）` : ''} · ${map.keyframes.length} 关键帧`;
  const alignment = map.alignment;
  const detail = map.alignment.source === 'fixed_scene' ? (state.recording.summary.scene?.scope === 'task_poster' ? '固定地图已对齐到任务海报坐标' : '固定场景坐标 · 验收残差不是真实误差') : map.coordinates === 'trajectory'
    ? `展示拟合 ${(alignment.rmse_m * 1000).toFixed(1)} mm · 非真实误差`
    : `原始地图坐标 · 不叠加轨迹：${alignment.reason}`;
  $('map-status').textContent = `${count} · ${detail}`;
  updateMapLegend();
}
function updateMapLegend() {
  const sceneInfo = state.recording?.summary?.scene;
  const axes = sceneInfo?.scope === 'task_poster' ? '任务海报坐标（中心 · +Z 沿重力竖直向上）'
    : sceneInfo?.scope === 'local' ? '局部米制坐标 · Z 朝上'
      : '地图坐标 · Z 朝上';
  $('frame-description').textContent = axes;
  $('scene-scale').textContent = scene.rawMap ? '地图单位 · 朝向未对齐' : `单位 m · ${axes}`;
  $('legend-track').parentElement.hidden = scene.rawMap;
  $('legend-current').hidden = scene.rawMap;
  $('legend-companion').hidden = scene.rawMap || !state.recording?.companion_tracks?.[state.track];
  $('legend-poster').hidden = scene.rawMap || !scene.showPoster || !state.recording?.poster_board;
  $('legend-map').hidden = !scene.showMap || !scene.map;
  updateVioControls();
  $('show-map-axes').disabled = !scene.showMap || !scene.map;
  $('show-world-axes').disabled = !state.recording || scene.rawMap;
  $('show-world-axes').title = scene.rawMap ? '此子地图未对齐，不能叠加世界坐标轴' : `轨迹原点与坐标轴，单位为米 · ${axes}`;
}
function setChartMode(mode) {
  state.chartMode = mode;
  document.querySelectorAll('[data-chart]').forEach(button => button.classList.toggle('active', button.dataset.chart === mode));
  updateChart();
}
function updateChart() {
  const recording = state.recording;
  if (!recording) return;
  const track = recording.tracks[state.track];
  const companion = recording.companion_tracks?.[state.track];
  const hasDistance = Boolean(recording.tag_distance || recording.companion?.tag_distance);
  document.querySelector('[data-chart="distance"]').disabled = !hasDistance;
  if (state.chartMode === 'distance' && !hasDistance) {
    state.chartMode = 'speed';
    document.querySelectorAll('[data-chart]').forEach(button => button.classList.toggle('active', button.dataset.chart === 'speed'));
  }
  const times = recording.times;
  if (state.chartMode === 'height') {
    $('chart-title').textContent = '高度变化 Z(t)';
    $('chart-unit').textContent = 'm';
    chart.load(times, track.position.map(p => p[2]), companion ? companion.position.map(p => p[2]) : null,
      { zeroBase: false, unit: 'm', decimals: 2 });
  } else if (state.chartMode === 'distance') {
    $('chart-title').textContent = '夹爪标签中心距';
    $('chart-unit').textContent = 'mm';
    const primaryDist = recording.tag_distance ? recording.tag_distance.distance_mm : times.map(() => null);
    let companionDist = null;
    if (recording.companion?.tag_distance) {
      const otherTimes = recording.companion.times;
      const otherValues = recording.companion.tag_distance.distance_mm;
      companionDist = times.map(t => otherValues[nearestIndex(otherTimes, t)]);
    }
    chart.load(times, primaryDist, companionDist, { zeroBase: false, unit: 'mm', decimals: 1 });
  } else {
    $('chart-title').textContent = '运动速度';
    $('chart-unit').textContent = 'm/s';
    chart.load(times, track.speed, companion?.speed || null, { zeroBase: true, unit: 'm/s', decimals: 2 });
  }
}
function setTrack(track) {
  if (!state.recording?.tracks[track]) return;
  state.track = track; scene.track = track;
  const primaryLabel = state.recording.primary_arm === 'right' ? '右手' : '左手';
  const companionLabel = state.recording.companion?.arm === 'right' ? '右手' : '左手';
  const paired = Boolean(state.recording.companion);
  const referenceNames = { flange: '法兰', camera: '相机光心', imu: 'IMU 原点' };
  const reference = referenceNames[track];
  $('legend-track').textContent = `${paired ? primaryLabel + ' ' : ''}${reference} 轨迹`;
  $('legend-companion-text').textContent = `${companionLabel} ${reference} 轨迹`;
  const overlayNames = Object.keys(state.recording.tracks).filter(name => name !== track)
    .map(name => referenceNames[name]);
  $('overlay-label').textContent = paired ? `叠加${primaryLabel}其他参考点` : '叠加其他参考点';
  $('overlay-control').title = overlayNames.length
    ? `用虚线叠加${paired ? primaryLabel + '的' : '同一设备的'}${overlayNames.join('、')}的轨迹`
    : '本次记录没有其他参考点轨迹';
  const chartLegend = $('chart-hand-legend');
  chartLegend.hidden = !state.recording.companion_tracks?.[track];
  chartLegend.querySelector('[data-primary]').textContent = primaryLabel;
  chartLegend.querySelector('[data-companion]').textContent = companionLabel;
  $('legend-color').style.background = state.recording.companion ? '#8ee3bf' : { flange: '#8ee3bf', camera: '#91b7f4', imu: '#d9b67b' }[track];
  document.querySelectorAll('[data-track]').forEach(button => button.classList.toggle('active', button.dataset.track === track));
  $('stat-path').replaceChildren(document.createTextNode(state.recording.tracks[track].path_length.toFixed(2)), unit(' m'));
  $('stat-path').previousElementSibling.textContent = track === 'flange' ? '法兰路程' : track === 'camera' ? '相机路程' : 'IMU 路程';
  const summary = state.recording.summary;
  const poster = summary.environment_poster;
  const jointSupport = summary.position_support?.fractions?.position_supported;
  if (poster?.status === 'fused' && Number.isFinite(jointSupport)) {
    $('coverage-label').textContent = '共同位置支持';
    $('stat-coverage').replaceChildren(document.createTextNode((jointSupport * 100).toFixed(0)), unit(' %'));
  } else {
    const coverage = summary.constraint_fraction?.full;
    $('coverage-label').textContent = summary.reconstruction_backend === 'poster_vio' ? '自然特征覆盖'
      : summary.mode === 'scene' ? '地图定位覆盖' : '视觉定位覆盖';
    $('stat-coverage').replaceChildren(document.createTextNode(Number.isFinite(coverage) ? (coverage * 100).toFixed(0) : '—'), unit(' %'));
  }
  const posterRms = poster?.final_reprojection_rms_px;
  $('stat-poster-wrap').hidden = !Number.isFinite(posterRms);
  if (Number.isFinite(posterRms)) $('stat-poster-rms').replaceChildren(document.createTextNode(posterRms.toFixed(2)), unit(' px'));
  updateChart();
  playback.redraw();
  updateMapLegend();
}
function frameLabel(frame) {
  if (frame?.source_video_frame != null) return `原片帧 ${frame.source_video_frame}`;
  return frame?.video_frame != null ? `视频帧 ${frame.video_frame}` : '帧 —';
}
function renderHandReadout(root, hand, index) {
  root.querySelector('[data-quality]').textContent = formatFrameDiagnostics(hand.frames?.[index], hand.summary);
  const distance = root.querySelector('[data-distance]');
  distance.hidden = !hand.tag_distance;
  if (!distance.hidden) {
    const value = formatTagDistance(hand.tag_distance, index);
    if (value !== '—') {
      distance.textContent = `标签中心距 ${value} mm（实测）`;
    } else {
      const interp = interpolatedTagDistance(hand.tag_distance, hand.times, index);
      distance.textContent = Number.isFinite(interp)
        ? `标签中心距 缺失（插值约 ${interp.toFixed(2)} mm）`
        : '标签中心距 缺失';
    }
  }
}
function renderFrame(index) {
  const recording = state.recording;
  const track = recording.tracks[state.track], p = track.position[index], q = track.quaternion[index], frame = recording.frames[index];
  ['x', 'y', 'z'].forEach((axis, k) => { $(`pose-${axis}`).textContent = p[k].toFixed(4); });
  $('pose-speed').textContent = track.speed[index].toFixed(3);
  const quality = frameQuality(frame, recording.summary);
  $('pose-constraint').textContent = formatFrameDiagnostics(frame, recording.summary);
  $('pose-constraint').style.color = qualityColors[quality];
  $('detail-quaternion').textContent = q.map(value => value.toFixed(3)).join('  ');
  const time = recording.times[index];
  const companionTrack = recording.companion_tracks?.[state.track];
  if (companionTrack) {
    const cp = companionTrack.position[index];
    const companionLabel = recording.companion?.arm === 'right' ? '右手' : '左手';
    $('companion-label-x').replaceChildren(document.createTextNode(`${companionLabel} X `), unit('m'));
    $('companion-label-y').replaceChildren(document.createTextNode(`${companionLabel} Y `), unit('m'));
    $('companion-label-z').replaceChildren(document.createTextNode(`${companionLabel} Z `), unit('m'));
    ['x', 'y', 'z'].forEach((axis, k) => { $(`companion-pose-${axis}`).textContent = cp[k].toFixed(4); });
    $('companion-pose-speed').textContent = companionTrack.speed[index].toFixed(3);
    $('bimanual-distance').textContent = Math.hypot(p[0] - cp[0], p[1] - cp[1], p[2] - cp[2]).toFixed(4);
    $('companion-pose-readout').hidden = false;
  } else {
    $('companion-pose-readout').hidden = true;
  }
  if (recording.companion) {
    const otherIndex = nearestIndex(recording.companion.times, time);
    renderHandReadout($('primary-readout'), recording, index);
    const otherRoot = $('companion-video');
    renderHandReadout(otherRoot, recording.companion, otherIndex);
    otherRoot.querySelector('[data-frame-label]').textContent = frameLabel(recording.companion.frames?.[otherIndex]);
    $('tag-distance-readout').hidden = true;
  } else {
    const distanceReadout = tagDistanceReadout(recording, index);
    $('tag-distance-readout').hidden = !distanceReadout.isVisible;
    $('tag-distance-value').textContent = distanceReadout.text;
  }
  $('timeline').value = index;
  $('frame-counter').textContent = `FRAME ${index + 1} / ${recording.times.length}`;
  $('video-frame-label').textContent = frameLabel(frame);
  $('current-time').textContent = formatTime(recording.times[index] - recording.times[0]);
  scene.index = index; scene.draw(); chart.index = index; chart.draw();
  qualityTimeline.select(time);
}
$('show-pose').addEventListener('change', event => { scene.pose = event.target.checked; scene.draw(); });
$('show-overlay').addEventListener('change', event => { scene.overlay = event.target.checked; scene.draw(); });
$('map-select').addEventListener('change', selectMap);
$('show-map').addEventListener('change', event => {
  scene.showMap = event.target.checked; scene.fit(); scene.draw(); updateMapLegend();
});
$('show-keyframes').addEventListener('change', event => { scene.keyframes = event.target.checked; scene.draw(); });
$('show-map-axes').addEventListener('change', event => { scene.showMapAxes = event.target.checked; scene.draw(); });
$('show-world-axes').addEventListener('change', event => { scene.showWorldAxes = event.target.checked; scene.draw(); });
$('show-poster').addEventListener('change', event => {
  scene.showPoster = event.target.checked; scene.fit(); scene.draw(); updateMapLegend();
});
$('show-vio-rays').addEventListener('change', event => {
  scene.showRays = event.target.checked; scene.draw(); updateVioControls();
});
$('show-vio-landmarks').addEventListener('change', event => {
  scene.showLandmarks = event.target.checked; scene.draw(); updateVioControls();
});
$('show-vio-culled').addEventListener('change', event => {
  scene.showCulled = event.target.checked; scene.draw(); updateVioControls();
});
document.querySelectorAll('[data-track]').forEach(button => button.addEventListener('click', () => setTrack(button.dataset.track)));
document.querySelectorAll('[data-chart]').forEach(button => button.addEventListener('click', () => setChartMode(button.dataset.chart)));
function setView(view) { scene.view(view); document.querySelectorAll('[data-view]').forEach(button => button.classList.toggle('active', button.dataset.view === view)); }
document.querySelectorAll('[data-view]').forEach(button => button.addEventListener('click', () => setView(button.dataset.view)));
$('help-button').addEventListener('click', () => $('help-dialog').showModal());
$('exclude-toggle').addEventListener('click', toggleExclusion);
$('details-button').addEventListener('click', async () => {
  const recording = state.recording;
  if (!recording) return;
  const track = state.track;
  const dialog = $('details-dialog');
  const content = $('details-text');
  content.textContent = '正在读取本次记录…';
  dialog.showModal();
  try {
    const details = await api(`/api/recordings/${recording.id}/details`);
    if (state.recording !== recording || !dialog.open) return;
    content.textContent = JSON.stringify({ ...details, extent_m: recording.tracks[track].extent, notes: recording.notes }, null, 2);
  } catch (error) {
    if (state.recording === recording && dialog.open) content.textContent = `读取失败：${error.message}`;
  }
});
document.querySelectorAll('[data-close]').forEach(button => button.addEventListener('click', () => $(button.dataset.close).close()));
document.addEventListener('keydown', event => {
  if (/INPUT|SELECT|TEXTAREA/.test(event.target.tagName) || document.querySelector('dialog[open]')) return;
  if (event.code === 'Space' && event.target.tagName !== 'BUTTON') { event.preventDefault(); playback.toggle(); }
  else if (event.key === 'ArrowLeft') { event.preventDefault(); playback.step(-1); }
  else if (event.key === 'ArrowRight') { event.preventDefault(); playback.step(1); }
  else if (['r', 'R', '1', '2', '3', '4'].includes(event.key)) setView({ '2': 'top', '3': 'front', '4': 'side' }[event.key] || 'home');
  else if (event.key === '?') $('help-dialog').showModal();
});
library.refresh(true);
