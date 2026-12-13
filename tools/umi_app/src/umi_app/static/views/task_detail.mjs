import {api, h, fill, post, badge, fmtNumber, fmtTime, copyText, jobBadge, fmtDuration} from '../api.mjs';
import {ctx} from '../app.mjs';
import {datasetBadge, formatParamDiffs, takeBar, NEXT_STEP} from './tasks.mjs';
import {openOrganize} from './organize.mjs';
import {dialogShell, openSolve, openExport} from './actions.mjs';

const CATEGORY = {
  succeeded: ['成功', 'ok'], local: ['仅局部（不导出）', 'warn'], failed: ['失败', 'bad'], pending: ['待求解', 'info'], excluded: ['已排除', 'muted'],
};
const STATUS_TEXT = {
  ok: ['新求解', '上次运行时重新求解并发布'],
  skipped: ['复用', '上次运行时命中缓存，直接复用历史发布结果'],
  local_ok: ['局部', '全局对齐未成功，仅生成局部轨迹（不参与导出）'],
  local_skipped: ['仅局部（复用）', '复用历史仅局部排障轨迹（不参与导出）'],
  pending: ['待求解', '尚未求解或刚恢复，需要运行求解'],
  planned: ['待求解', '尚未求解'],
};
const FILTERS = [['all', '全部'], ['attention', '需关注'], ['failed', '失败'], ['pending', '待求解'], ['excluded', '已排除']];
const QUICK_REASONS = ['夹爪测距异常', '跟踪丢失', '画面遮挡', '动作无效', '误录废片'];

function matches(take, filter) {
  if (filter === 'attention') return take.attention && !take.excluded;
  if (filter === 'all') return true;
  return take.category === filter;
}

function qualityCells(take) {
  const arms = Object.entries(take.quality);
  const cell = render => h('td', {class: 'nowrap'}, arms.length ? arms.map(([arm, metrics]) =>
    h('div', {}, arms.length > 1 ? h('small', {class: 'muted'}, arm === 'left' ? '左 ' : '右 ') : null, render(metrics))) : '—');
  return [
    cell(metrics => fmtNumber(metrics.gap_s, 2, 's')),
    cell(metrics => fmtNumber(metrics.poster_rms_px, 2, ' px')),
    cell(metrics => metrics.tag_distance_passed === false
      ? h('span', {class: 'warn-text', title: `最长缺 ${metrics.tag_longest_missing_frames} 帧`}, `未过 ${fmtNumber(100 * metrics.tag_valid_fraction, 0, '%')}`)
      : metrics.tag_distance_passed ? h('span', {class: 'ok-text'}, '通过') : '—'),
    cell(metrics => fmtNumber(metrics.gripper_span, 2)),
  ];
}

export function renderTaskDetail(root, taskId, params) {
  const state = {data: null, filter: params.get('filter') || 'all', query: '', open: null};
  const header = h('div', {class: 'page-head'});
  const cards = h('section', {class: 'cards'});
  const toolbar = h('div', {class: 'toolbar'});
  const batches = h('div', {class: 'batches'});
  fill(root, h('a', {class: 'back', href: '#/'}, '← 任务总览'), header, cards, toolbar, batches);
  const search = h('input', {type: 'search', class: 'search', placeholder: '筛选 take 名称或原因…',
    oninput: () => { state.query = search.value.trim().toLowerCase(); drawBatches(); }});

  function viewerLink(recordingId) {
    return `#/viewer?task=${encodeURIComponent(taskId)}${recordingId ? `&recording=${recordingId}` : ''}`;
  }

  async function submitExclusion(batch, take, excluded, reason) {
    try {
      await post(`/api/workbench/tasks/${encodeURIComponent(taskId)}/batches/${encodeURIComponent(batch.id)}/takes/${encodeURIComponent(take.name)}/exclusion`,
        {excluded, reason});
      ctx.toast(excluded ? `已排除 ${take.name}：重新导出后从数据集移除` : `已恢复 ${take.name}`, excluded ? 'warn' : 'ok');
      load();
    } catch (error) {
      ctx.toast(error.message, 'bad');
    }
  }

  function toggleExclusion(batch, take) {
    if (take.excluded) {
      submitExclusion(batch, take, false, '');
      return;
    }
    const reasonInput = h('input', {class: 'input', placeholder: '可选：填写排除原因（写入 excluded_takes.json）',
      value: take.suspicious.join('；')});
    const presets = [...new Set([...take.suspicious, ...QUICK_REASONS])];
    const submit = h('button', {type: 'submit', class: 'btn primary', onclick: async () => {
      submit.disabled = true;
      ctx.closeModal();
      await submitExclusion(batch, take, true, reasonInput.value.trim());
    }}, '确认排除');
    ctx.openModal(dialogShell(
      `排除 · ${batch.id}/${take.name}`,
      '软排除：保留原片与轨迹，后续求解和导出自动跳过，随时可点「恢复」。',
      [
        h('div', {class: 'field'}, h('label', {}, '快捷原因'),
          h('div', {class: 'quick-picks'}, presets.map(text => h('button', {
            type: 'button',
            class: 'pick-chip',
            onclick: () => { reasonInput.value = text; reasonInput.focus(); },
          }, text)))),
        h('div', {class: 'field'}, h('label', {}, '排除原因'), reasonInput),
      ],
      [h('button', {type: 'button', class: 'btn ghost', onclick: () => ctx.closeModal()}, '取消'), submit],
    ));
    reasonInput.focus();
  }

  async function showLog(batch, take) {
    const pre = h('pre', {class: 'terminal tall'}, '正在读取…');
    ctx.openModal(h('div', {class: 'dialog'},
      h('header', {}, h('div', {}, h('h2', {}, `${batch.id}/${take.name} · run.log`), h('p', {class: 'sub', id: 'log-path'})),
        h('button', {type: 'button', class: 'icon-btn', onclick: () => ctx.closeModal()}, '×')),
      h('div', {class: 'dialog-body'}, pre)), {wide: true});
    try {
      const log = await api(`/api/workbench/tasks/${encodeURIComponent(taskId)}/batches/${encodeURIComponent(batch.id)}/takes/${encodeURIComponent(take.name)}/log`);
      pre.textContent = (log.truncated ? `……（仅显示末尾 256 KB，共 ${(log.size / 1024).toFixed(0)} KB）\n` : '') + log.content;
      document.getElementById('log-path').textContent = log.path;
      pre.scrollTop = pre.scrollHeight;
    } catch (error) {
      pre.textContent = error.message;
    }
  }

  function drawHeader() {
    const data = state.data;
    const [label, tone] = NEXT_STEP[data.next_step] || [data.next_step, 'muted'];
    const failedTargets = data.batches.flatMap(batch => batch.takes.filter(take => take.category === 'failed')
      .map(take => `${taskId}/${batch.id}/${take.name}`));
    const next = data.next_step;
    fill(header,
      h('div', {}, h('span', {class: 'eyebrow'}, 'TASK'), h('h1', {}, taskId, ' ', badge(label, tone)),
        h('p', {class: 'sub'}, `${data.arm_label} · ${data.kits.join('、') || '尚无套件'} · ${data.batch_count} 个批次`),
        data.instruction ? h('p', {class: 'instruction'}, '“', data.instruction, '”') : null),
      h('div', {class: 'head-actions'},
        h('button', {class: 'btn ghost', onclick: () => load()}, '刷新'),
        h('button', {class: `btn ${next === 'organize' ? 'primary' : ''}`, onclick: () => openOrganize(taskId),
          disabled: !data.raw.exists}, '归档预览'),
        failedTargets.length ? h('button', {class: 'btn warn', onclick: () => openSolve(failedTargets,
          {title: `重试失败 take（${failedTargets.length}）`})}, `重试失败 ${failedTargets.length}`) : null,
        h('button', {class: `btn ${next === 'solve' ? 'primary' : 'info'}`, onclick: () => openSolve([taskId]),
          disabled: !data.batch_count}, '求解全部'),
        h('button', {class: `btn ${next === 'export' ? 'primary' : 'accent'}`, onclick: () => openExport([taskId]),
          disabled: !data.batch_count || ['no_exportable', 'error'].includes(data.dataset.state) || (!data.dataset.exportable && data.dataset.state === 'empty')}, '导出'),
        h('a', {class: 'btn', href: viewerLink(null)}, '3D 抽检')));
  }

  function drawCards() {
    const data = state.data;
    const takes = data.takes;
    const dataset = data.dataset;
    const snippet = data.openpi_snippet;
    fill(cards,
      h('div', {class: 'card'}, h('span', {class: 'eyebrow'}, 'RAW · 原片'),
        data.raw.exists ? h('strong', {}, `${data.raw.files} 段`) : h('strong', {class: 'muted'}, '无目录'),
        h('p', {class: data.raw.unarchived ? 'warn-text' : 'muted'}, data.raw.unarchived ? `${data.raw.unarchived} 段未归档（按文件名估算，格式不符的原片也计入）` : '全部已归档'),
        h('code', {class: 'path'}, data.raw.path)),
      h('div', {class: 'card'}, h('span', {class: 'eyebrow'}, 'TASKS · 轨迹'),
        h('strong', {}, `${takes.succeeded}/${takes.total} 成功`), takeBar(takes),
        h('p', {class: 'muted'}, `失败 ${takes.failed} · 待求解 ${takes.pending} · 仅局部（不导出） ${takes.local} · 已排除 ${takes.excluded} · 需关注 ${takes.attention}`)),
      h('div', {class: 'card'}, h('span', {class: 'eyebrow'}, 'DATASET · 数据集'), h('div', {}, datasetBadge(dataset)),
        h('p', {class: 'muted'}, dataset.exported_at ? `最近导出 ${fmtTime(dataset.exported_at)} · ${dataset.episodes} 条 · ${dataset.fps || '—'} fps` : '尚未导出',
          ` · 当前可导出 ${dataset.exportable} 条`),
        dataset.state === 'no_exportable'
          ? h('p', {class: 'warn-text'}, '当前没有可导出的有效 take，已保留旧数据集供人工确认（OpenPI 配置复制已禁用）。')
          : null,
        dataset.params_match === false && dataset.param_diffs?.length
          ? h('p', {class: 'warn-text'}, `参数与当前预设不同：${formatParamDiffs(dataset.param_diffs)}（若为手动命令行覆写可忽略；需对齐预设请全量重导）`)
          : null,
        h('code', {class: 'path'}, dataset.path),
        dataset.error ? h('p', {class: 'error-text clamp', title: dataset.error}, `无法比对发布结果：${dataset.error}`) : null,
        snippet ? h('div', {class: 'snippet'},
          h('div', {class: 'snippet-head'},
            h('span', {class: 'eyebrow'}, 'OpenPI 数据集配置'),
            h('button', {class: 'btn small ghost', onclick: async () => ctx.toast((await copyText(snippet)) ? '已复制 OpenPI data 配置' : '复制失败', 'ok')}, '复制配置')),
          h('pre', {}, snippet)) : null),
      h('div', {class: 'card'}, h('span', {class: 'eyebrow'}, 'JOBS · 最近作业'),
        data.jobs.length ? h('ul', {class: 'mini-jobs'}, data.jobs.slice(0, 5).map(job => h('li', {},
          h('a', {href: `#/jobs/${job.id}`}, `#${job.id} ${job.title}`), ' ', jobBadge(job),
          h('small', {class: 'muted'}, ` ${fmtTime(job.created_at)} · ${fmtDuration(job.started_at, job.finished_at)}`)))) : h('p', {class: 'muted'}, '暂无作业')));
  }

  function drawToolbar() {
    const all = state.data.batches.flatMap(batch => batch.takes);
    fill(toolbar, search, h('div', {class: 'chips'}, FILTERS.map(([key, label]) => h('button', {
      class: `chip ${state.filter === key ? 'active' : ''}`, onclick: () => { state.filter = key; drawToolbar(); drawBatches(); },
    }, label, h('span', {}, all.filter(take => matches(take, key)).length)))));
  }

  function drawBatches() {
    const data = state.data;
    if (!data.batches.length) {
      fill(batches, h('div', {class: 'empty'}, '还没有归档批次。先点击「归档预览」把 raw/ 中的原片归档。'));
      return;
    }
    if (state.open === null) state.open = new Set(data.batches.slice(-2).map(batch => batch.id));
    fill(batches, ...data.batches.slice().reverse().map(batch => {
      const rows = batch.takes.filter(take => matches(take, state.filter)
        && `${take.name} ${take.reason} ${take.suspicious.join(' ')} ${take.excluded_reason}`.toLowerCase().includes(state.query));
      const counts = {};
      batch.takes.forEach(take => { counts[take.category] = (counts[take.category] || 0) + 1; });
      const details = h('details', {class: 'batch', open: rows.length > 0 && (state.filter !== 'all' || state.open.has(batch.id))},
        h('summary', {}, h('b', {}, batch.id), h('span', {class: 'muted'}, ` ${batch.kit || ''} · ${batch.takes.length} take`),
          ...Object.entries(counts).map(([key, value]) => badge(`${CATEGORY[key][0]} ${value}`, CATEGORY[key][1])),
          h('span', {class: 'muted'}, batch.solved_at ? ` · 最近求解 ${fmtTime(batch.solved_at)}` : ' · 尚未求解'),
          h('span', {class: 'spacer'}),
          h('button', {class: 'btn small', onclick: event => { event.preventDefault(); openSolve([`${taskId}/${batch.id}`]); }}, '求解此批次')),
        rows.length ? h('table', {class: 'grid takes'},
          h('thead', {}, h('tr', {}, h('th', {}, 'Take'), h('th', {}, '状态'), h('th', {}, '后端'), h('th', {}, '时长'),
            h('th', {title: '位置约束最大连续缺口（上限 2.0s）'}, '定位缺口'),
            h('th', {title: '环境海报重投影 RMS 误差（上限 5.0 px）'}, '海报误差'),
            h('th', {title: '夹爪开合测距检查（未通过表示缺失偏多，不代表失败）'}, '夹爪测距'),
            h('th', {title: '夹爪闭合度变化幅度（< 0.25 会标为需关注）'}, '夹爪幅度'),
            h('th', {class: 'wide'}, '提示'), h('th', {}, ''))),
          h('tbody', {}, rows.map(take => {
            const [label, tone] = CATEGORY[take.category];
            const [statusText, statusTip] = STATUS_TEXT[take.status] || [take.status, ''];
            return h('tr', {class: take.excluded ? 'dim' : ''},
              h('td', {class: 'nowrap'}, h('b', {}, take.name)),
              h('td', {class: 'nowrap'}, badge(label, tone),
                h('small', {class: 'muted', title: statusTip}, ` ${statusText}`)),
              h('td', {class: 'muted'}, take.backend || '—'),
              h('td', {class: 'nowrap'}, fmtNumber(take.duration_s, 1, 's')),
              ...qualityCells(take),
              h('td', {class: 'wide'}, take.excluded ? h('div', {class: 'muted'}, `已排除${take.excluded_reason ? `：${take.excluded_reason}` : ''}`) : null,
                take.suspicious.map(reason => h('div', {class: 'warn-text'}, `⚠ ${reason}`)),
                take.reason ? h('div', {class: take.category === 'failed' ? 'error-text clamp' : 'muted clamp', title: take.reason}, take.reason) : null),
              h('td', {class: 'nowrap row-actions'},
                take.recording_id ? h('a', {class: 'btn small', href: viewerLink(take.recording_id)}, '3D') : null,
                take.has_log ? h('button', {class: 'btn small ghost', onclick: () => showLog(batch, take)}, '日志') : null,
                h('button', {class: 'btn small ghost', onclick: () => openSolve([`${taskId}/${batch.id}/${take.name}`])}, '求解'),
                h('button', {class: `btn small ${take.excluded ? '' : 'ghost danger'}`, onclick: () => toggleExclusion(batch, take)},
                  take.excluded ? '恢复' : '排除')));
          }))) : h('p', {class: 'empty small'}, '此批次没有符合筛选条件的 take。'));
      details.addEventListener('toggle', () => {
        if (state.filter === 'all') details.open ? state.open.add(batch.id) : state.open.delete(batch.id);
      });
      return details;
    }));
  }

  let loading = false;
  async function load() {
    if (loading) return;
    loading = true;
    try {
      state.data = await api(`/api/workbench/tasks/${encodeURIComponent(taskId)}`);
      drawHeader(); drawCards(); drawToolbar(); drawBatches();
    } catch (error) {
      fill(header, h('div', {class: 'empty error'}, `读取任务失败：${error.message}`));
    } finally {
      loading = false;
    }
  }

  fill(header, h('div', {class: 'empty'}, '正在读取任务…'));
  load();
  const unsubscribe = ctx.onJobsChanged(load);
  return () => unsubscribe();
}
