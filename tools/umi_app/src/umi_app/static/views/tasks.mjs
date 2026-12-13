import {api, h, fill, badge, fmtTime} from '../api.mjs';
import {ctx} from '../app.mjs';
import {openOrganize} from './organize.mjs';
import {openSolve, openExport} from './actions.mjs';

export const NEXT_STEP = {
  organize: ['待归档', 'warn', '有新原片尚未归档'],
  solve: ['待求解', 'info', '有 take 待求解或失败'],
  export: ['待导出', 'accent', '数据集落后于最新结果'],
  no_exportable: ['无有效样本', 'warn', '当前没有可导出的有效 take，已保留旧数据集供人工确认'],
  error: ['数据集异常', 'bad', '发布结果或排除清单损坏，请先人工核对'],
  done: ['已完成', 'ok', '数据集与结果一致'],
  orphan: ['仅数据集', 'muted', 'datasets/ 下有数据集，但 tasks/ 中没有同名任务（可能用 --output 导出或任务已改名）'],
  empty: ['空任务', 'muted', '还没有数据'],
};

const FILTER_MATCH = {
  all: task => task.next_step !== 'orphan' && task.next_step !== 'empty',
  organize: task => task.next_step === 'organize',
  solve: task => task.next_step === 'solve',
  export: task => task.next_step === 'export',
  done: task => task.next_step === 'done',
  attention: task => task.takes.attention > 0 || task.next_step === 'error' || task.next_step === 'no_exportable',
  other: task => task.next_step === 'orphan' || task.next_step === 'empty',
};

function fmtDiffVal(val, unit = '') {
  if (val === null || val === undefined) return '未设置/未记录';
  return `${val}${unit ? ` ${unit}` : ''}`;
}

export function formatParamDiffs(diffs) {
  return (diffs || []).map(d => `${d.label}：${fmtDiffVal(d.exported, d.unit)}（当前预设 ${fmtDiffVal(d.preset, d.unit)}）`).join('；');
}

export function datasetBadge(dataset) {
  if (dataset.state === 'up_to_date') {
    if (dataset.params_match === false) {
      return badge(`样本已同步 ${dataset.episodes} 条 · 参数不同`, 'warn',
        `${dataset.path}\n样本一致，但导出参数与当前预设不同：${formatParamDiffs(dataset.param_diffs)}`);
    }
    return badge(`已同步 ${dataset.episodes} 条`, 'ok', dataset.path);
  }
  if (dataset.state === 'stale') {
    const parts = [dataset.to_add ? `+${dataset.to_add}` : '', dataset.to_remove ? `−${dataset.to_remove}` : ''].filter(Boolean);
    const paramNote = dataset.params_match === false ? `\n参数不同：${formatParamDiffs(dataset.param_diffs)}` : '';
    return badge(`需更新 ${parts.join(' ')}`, 'accent', `${dataset.path}\n已导出 ${dataset.episodes} 条；新增/变更 ${dataset.to_add}，需移除 ${dataset.to_remove}${paramNote}`);
  }
  if (dataset.state === 'not_exported') return badge(`未导出 · 可导 ${dataset.exportable}`, 'muted', dataset.path);
  if (dataset.state === 'no_exportable') return badge(`无有效样本 · 保留旧 ${dataset.episodes} 条`, 'warn', `${dataset.path}\n当前无有效可导出 take，已保留旧数据集供人工确认`);
  if (dataset.state === 'orphan') return badge(`仅数据集 ${dataset.episodes} 条`, 'muted', `${dataset.path}\ntasks/ 中没有同名任务`);
  if (dataset.state === 'error') return badge('无法比对', 'bad', dataset.error || '');
  return badge('—', 'muted');
}

export function takeBar(takes) {
  const total = Math.max(1, takes.total);
  const segment = (key, tone, label) => takes[key]
    ? h('i', {class: `seg ${tone}`, style: {width: `${(100 * takes[key]) / total}%`}, title: `${label} ${takes[key]}`}) : null;
  return h('div', {class: 'take-bar', title: `共 ${takes.total} 条 take`},
    segment('succeeded', 'ok', '成功'), segment('local', 'warn', '仅局部（不导出）'), segment('failed', 'bad', '失败'),
    segment('pending', 'info', '待求解'), segment('excluded', 'muted', '已排除'));
}

function kpi(label, value, hint, tone = '', onClick = null) {
  return h('div', {
    class: `kpi ${tone} ${onClick ? 'clickable' : ''}`,
    onclick: onClick,
    title: onClick ? '点击筛选相关任务' : null,
  }, h('span', {}, label), h('strong', {}, value), hint ? h('small', {}, hint) : null);
}

export function primaryAction(task) {
  const step = task.next_step;
  if (step === 'organize') return h('button', {class: 'btn small warn', onclick: () => openOrganize(task.id)}, '归档预览');
  if (step === 'solve') return h('button', {class: 'btn small info', onclick: () => openSolve([task.id])}, '求解');
  if (step === 'export') {
    const hasDiff = task.dataset?.params_match === false && task.dataset?.param_diffs?.length;
    return h('button', {class: 'btn small accent', onclick: () => openExport([task.id], {
      paramDiffNote: hasDiff ? formatParamDiffs(task.dataset.param_diffs) : '',
      recommendFull: Boolean(hasDiff),
    })}, '导出');
  }
  return null;
}

export function renderTasks(root, params) {
  const state = {filter: params.get('filter') || 'all', query: '', selected: new Set(), data: null};
  const kpis = h('section', {class: 'kpis'});
  const search = h('input', {type: 'search', class: 'search', placeholder: '搜索任务名或指令…',
    oninput: () => { state.query = search.value.trim().toLowerCase(); draw(); }});
  const filters = h('div', {class: 'chips'});
  const bulk = h('div', {class: 'bulk'});
  const table = h('div', {class: 'table-wrap'});
  const roots = h('p', {class: 'footnote'});
  fill(root,
    h('div', {class: 'page-head'},
      h('div', {}, h('span', {class: 'eyebrow'}, 'TASKS'), h('h1', {}, '任务总览'),
        h('p', {class: 'sub'}, '目录即真相：raw/ 原片 → tasks/ 批次与轨迹 → datasets/ LeRobot 数据集。')),
      h('div', {class: 'head-actions'},
        h('button', {class: 'btn ghost', onclick: () => load({refresh: true})}, '刷新'),
        h('button', {class: 'btn primary', onclick: () => openOrganize('')}, '归档原片…'))),
    kpis,
    h('div', {class: 'toolbar'}, search, filters, bulk),
    table, roots);

  function setFilter(key) {
    state.filter = key;
    draw();
  }

  function draw() {
    const data = state.data;
    if (!data) return;
    const totals = data.totals;
    const counts = {all: 0, attention: 0, other: 0};
    for (const task of data.tasks) {
      counts[task.next_step] = (counts[task.next_step] || 0) + 1;
      if (FILTER_MATCH.all(task)) counts.all += 1;
      if (FILTER_MATCH.attention(task)) counts.attention += 1;
      if (FILTER_MATCH.other(task)) counts.other += 1;
    }
    fill(kpis,
      kpi('任务', totals.tasks, totals.other_tasks ? `另 ${totals.other_tasks} 个历史/其它` : '', '', () => setFilter('all')),
      kpi('待归档原片', totals.raw_unarchived, '按文件名估算', totals.raw_unarchived ? 'warn' : '',
        counts.organize ? () => setFilter('organize') : null),
      kpi('Take', totals.total, `成功 ${totals.succeeded} · 待求解 ${totals.pending}`, '', () => setFilter('all')),
      kpi('失败', totals.failed, '', totals.failed ? 'bad' : '', counts.solve ? () => setFilter('solve') : null),
      kpi('需关注', totals.attention, '可疑 / 测距未过 / 失败', totals.attention ? 'warn' : '',
        counts.attention ? () => setFilter('attention') : null),
      kpi('已导出 episode', totals.episodes, totals.stale_datasets ? `${totals.stale_datasets} 个数据集待更新` : '全部同步',
        totals.stale_datasets ? 'accent' : 'ok', counts.export ? () => setFilter('export') : null));
    const chips = [['all', '全部'], ['organize', '待归档'], ['solve', '待求解'], ['export', '待导出'],
      ['attention', '需关注'], ['done', '已完成'], ...(counts.other ? [['other', '历史/其它']] : [])];
    fill(filters, ...chips.map(([key, label]) => h('button', {
      class: `chip ${state.filter === key ? 'active' : ''}`,
      onclick: () => setFilter(key),
    }, label, h('span', {}, counts[key] || 0))));

    const matcher = FILTER_MATCH[state.filter] || FILTER_MATCH.all;
    const rows = data.tasks.filter(task => matcher(task) && `${task.id} ${task.instruction}`.toLowerCase().includes(state.query));
    const selected = [...state.selected].filter(id => data.tasks.some(task => task.id === id));
    const runnable = selected.filter(id => data.tasks.find(task => task.id === id).batch_count > 0);
    const skipped = selected.length - runnable.length;
    fill(bulk, selected.length ? h('span', {class: 'muted'}, `已选 ${selected.length} 个任务`,
      skipped ? `（${skipped} 个没有归档批次，将跳过）` : '') : null,
    h('button', {class: 'btn small', disabled: !runnable.length, onclick: () => openSolve(runnable)}, '批量求解'),
    h('button', {class: 'btn small', disabled: !runnable.length, onclick: () => {
      const diffTasks = runnable
        .map(id => data.tasks.find(task => task.id === id))
        .filter(task => task?.dataset?.params_match === false && task?.dataset?.param_diffs?.length);
      openExport(runnable, {
        paramDiffNote: diffTasks.length ? diffTasks.map(task => `${task.id}（${formatParamDiffs(task.dataset.param_diffs)}）`).join('；') : '',
        recommendFull: diffTasks.length > 0,
      });
    }}, '批量导出'));
    const allBox = h('input', {type: 'checkbox', checked: rows.length > 0 && rows.every(task => state.selected.has(task.id)),
      onchange: () => { rows.forEach(task => (allBox.checked ? state.selected.add(task.id) : state.selected.delete(task.id))); draw(); }});
    fill(table, h('table', {class: 'grid'},
      h('thead', {}, h('tr', {}, h('th', {class: 'check'}, allBox), h('th', {}, '任务'), h('th', {}, '手别'),
        h('th', {}, '原片 raw/'), h('th', {class: 'wide'}, 'Take 进度'),
        h('th', {title: '包含：失败、夹爪测距未通过、或夹爪开合幅度过小'}, '需关注'),
        h('th', {}, '数据集'), h('th', {}, '状态'), h('th', {}, '最近活动'), h('th', {}, ''))),
      h('tbody', {}, rows.length ? rows.map(task => {
        const [label, tone, hint] = NEXT_STEP[task.next_step] || [task.next_step, 'muted', ''];
        const box = h('input', {type: 'checkbox', checked: state.selected.has(task.id),
          onchange: () => { box.checked ? state.selected.add(task.id) : state.selected.delete(task.id); draw(); }});
        return h('tr', {class: 'row-link', onclick: event => {
          if (!event.target.closest('button, input, a')) {
            const suffix = state.filter === 'attention' ? '?filter=attention' : '';
            ctx.navigate(`#/task/${encodeURIComponent(task.id)}${suffix}`);
          }
        }},
        h('td', {class: 'check'}, box),
        h('td', {}, h('a', {class: 'task-name', href: `#/task/${encodeURIComponent(task.id)}${state.filter === 'attention' ? '?filter=attention' : ''}`}, task.id),
          task.instruction ? h('div', {class: 'muted clamp'}, task.instruction) : null),
        h('td', {}, task.arm_label),
        h('td', {}, task.raw.exists ? h('span', {}, `${task.raw.files} 段`,
          task.raw.unarchived ? h('b', {class: 'warn-text'}, ` · 未归档 ${task.raw.unarchived}`) : null) : h('span', {class: 'muted'}, '—')),
        h('td', {class: 'wide'}, task.takes.total ? [takeBar(task.takes), h('small', {class: 'muted'},
          `${task.takes.succeeded}/${task.takes.total} 成功`, task.takes.failed ? ` · ${task.takes.failed} 失败` : '',
          task.takes.pending ? ` · ${task.takes.pending} 待求解` : '', task.takes.excluded ? ` · ${task.takes.excluded} 排除` : '',
          task.batch_count ? ` · ${task.batch_count} 批次` : '')] : h('span', {class: 'muted'}, '—')),
        h('td', {}, task.takes.attention
          ? h('a', {href: `#/task/${encodeURIComponent(task.id)}?filter=attention`, title: '查看需关注的 take'},
            badge(String(task.takes.attention), 'warn'))
          : h('span', {class: 'muted'}, '0')),
        h('td', {}, datasetBadge(task.dataset)),
        h('td', {}, badge(label, tone, hint)),
        h('td', {class: 'muted nowrap', title: task.last_activity || ''}, fmtTime(task.last_activity)),
        h('td', {class: 'nowrap'}, primaryAction(task)));
      }) : h('tr', {}, h('td', {colspan: 10, class: 'empty'}, '没有匹配的任务。')))));
    roots.textContent = `数据根目录 ${data.roots.data}`;
  }

  let loading = false;
  async function load({refresh = false} = {}) {
    if (loading) return;  // 上一次扫描还没返回时不重复请求
    loading = true;
    try {
      state.data = await api(refresh ? '/api/workbench/overview?refresh=1' : '/api/workbench/overview');
      draw();
    } catch (error) {
      fill(table, h('div', {class: 'empty error'}, `读取失败：${error.message}`));
    } finally {
      loading = false;
    }
  }

  fill(table, h('div', {class: 'empty'}, '正在扫描数据目录…（首次启动需解析全部批次清单）'));
  load();
  const unsubscribe = ctx.onJobsChanged(load);
  const timer = setInterval(load, 15000);
  return () => { unsubscribe(); clearInterval(timer); };
}
