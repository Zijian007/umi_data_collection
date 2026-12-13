import test from 'node:test';
import assert from 'node:assert/strict';

function makeClassList() {
  const tokens = new Set();
  return {
    add: (...names) => names.forEach(n => tokens.add(n)),
    remove: (...names) => names.forEach(n => tokens.delete(n)),
    toggle: (name, force) => {
      if (force === undefined) {
        if (tokens.has(name)) { tokens.delete(name); return false; }
        tokens.add(name); return true;
      }
      if (force) tokens.add(name); else tokens.delete(name);
      return Boolean(force);
    },
    contains: name => tokens.has(name),
    toString: () => [...tokens].join(' '),
  };
}

function makeElement(tagName, id = null) {
  const attrs = {};
  const listeners = new Map();
  const classList = makeClassList();
  const el = new globalThis.Node();
  Object.assign(el, {
    nodeType: 1,
    tagName: tagName.toUpperCase(),
    id: id || '',
    attrs,
    style: {},
    dataset: {},
    classList,
    children: [],
    parentNode: null,
    value: '',
    checked: false,
    disabled: false,
    hidden: false,
    open: false,
    setAttribute(k, v) {
      attrs[k] = String(v);
      if (k === 'id') el.id = String(v);
      if (k === 'value') el.value = String(v);
      if (k === 'disabled') el.disabled = true;
      if (k === 'checked') el.checked = true;
    },
    append(...nodes) {
      for (const item of nodes) {
        if (!item) continue;
        const node = typeof item === 'string' ? { nodeType: 3, textContent: item } : item;
        if (node.nodeType === 1) node.parentNode = el;
        el.children.push(node);
      }
    },
    prepend(...nodes) {
      const converted = nodes.filter(Boolean).map(item => {
        if (typeof item === 'string') return { nodeType: 3, textContent: item };
        if (item.nodeType === 1) item.parentNode = el;
        return item;
      });
      el.children = [...converted, ...el.children];
    },
    replaceChildren(...nodes) {
      el.children = [];
      el.append(...nodes);
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatch(type, event = {}) {
      for (const fn of listeners.get(type) || []) fn({ target: el, preventDefault() {}, ...event });
    },
    click() { el.dispatch('click'); },
    focus() {},
    remove() {},
    showModal() { el.open = true; },
    close() { el.open = false; el.onclose?.(); },
    querySelector(selector) {
      return el.querySelectorAll(selector)[0] || null;
    },
    querySelectorAll(selector) {
      const matches = [];
      const visit = node => {
        if (node.nodeType !== 1) return;
        let ok = false;
        if (selector.startsWith('.')) ok = node.classList.contains(selector.slice(1));
        else if (selector.startsWith('[')) {
          const inner = selector.slice(1, -1);
          ok = inner === 'data-nav' ? 'nav' in node.dataset : inner in node.attrs;
        } else if (selector === 'input:checked') {
          ok = node.tagName === 'INPUT' && Boolean(node.checked);
        } else {
          ok = node.tagName === selector.toUpperCase();
        }
        if (ok) matches.push(node);
        for (const child of node.children) visit(child);
      };
      for (const child of el.children) visit(child);
      return matches;
    },
  });
  Object.defineProperties(el, {
    className: {
      get() { return classList.toString(); },
      set(val) {
        for (const cur of classList.toString().split(/\s+/).filter(Boolean)) classList.remove(cur);
        for (const tok of String(val || '').split(/\s+/).filter(Boolean)) classList.add(tok);
      },
    },
    textContent: {
      get() { return el.children.map(c => c.textContent ?? '').join(''); },
      set(val) {
        el.children = val === '' || val === null || val === undefined
          ? []
          : [{ nodeType: 3, textContent: String(val) }];
      },
    },
  });
  return el;
}

const byId = new Map();
let fetchMock = async () => ({ ok: true, status: 200, json: async () => ({}) });
const eventSources = [];
globalThis.Node = function Node() {};
globalThis.setInterval = () => 0;
const _realSetTimeout = globalThis.setTimeout;
globalThis.setTimeout = (fn, ms, ...args) => {
  const handle = _realSetTimeout(fn, ms, ...args);
  if (ms >= 500 && typeof handle?.unref === 'function') handle.unref();
  return handle;
};
for (const id of ['view', 'modal', 'modal-body', 'toasts', 'nav-active', 'lanes']) {
  byId.set(id, makeElement('div', id));
}
globalThis.window = {
  addEventListener() {},
  scrollTo() {},
  setInterval: () => 0,
};
globalThis.location = { hash: '#/', origin: 'http://127.0.0.1:9090' };
globalThis.document = {
  body: makeElement('body'),
  getElementById: id => byId.get(id) || makeElement('div', id),
  createElement: tag => makeElement(tag),
  createTextNode: text => Object.assign(new globalThis.Node(), { nodeType: 3, textContent: String(text) }),
  querySelectorAll: () => [],
};
globalThis.EventSource = class MockEventSource {
  constructor() {
    this.handlers = new Map();
    eventSources.push(this);
  }
  addEventListener(type, fn) {
    if (!this.handlers.has(type)) this.handlers.set(type, []);
    this.handlers.get(type).push(fn);
  }
  emit(type, payload) {
    for (const fn of this.handlers.get(type) || []) fn({ data: JSON.stringify(payload) });
  }
  close() {}
};
globalThis.fetch = (url, opts) => fetchMock(url, opts);

const { jobBadge } = await import('../../tools/umi_app/src/umi_app/static/api.mjs');
const { ctx } = await import('../../tools/umi_app/src/umi_app/static/app.mjs');
const { datasetBadge, renderTasks } = await import('../../tools/umi_app/src/umi_app/static/views/tasks.mjs');
const { openSolve, openExport } = await import('../../tools/umi_app/src/umi_app/static/views/actions.mjs');
const { renderTaskDetail } = await import('../../tools/umi_app/src/umi_app/static/views/task_detail.mjs');
const { openOrganize } = await import('../../tools/umi_app/src/umi_app/static/views/organize.mjs');
const { renderJobs } = await import('../../tools/umi_app/src/umi_app/static/views/jobs.mjs');

const flush = () => new Promise(resolve => setTimeout(resolve, 25));

test('organize flow binds preview_id and blocks stale confirm on file change', async () => {
  const calls = [];
  const previewResult = {
    preview_id: 'prev_abc123',
    can_commit: true,
    blocked_reason: null,
    task: { id: 'cup', arm: 'right', arm_label: '右手', instruction: 'Pick', kits: ['k1'], inherited_fields: [] },
    scan: { discovered: 1, indexed: 1, archived: 0, duplicates: 0, errors: [] },
    warnings: { invalid_format: [], other_kit: [] },
    batches: [{
      batch_id: '20261201_001',
      kit: 'k1',
      take_count: 1,
      ready: true,
      single_arm_takes: [],
      errors: [],
      items: [{ kind: 'take', label: 'take_001', members: [{ arm: 'right', file: 'VID.insv', duration_s: 8.0 }] }],
    }],
    commit: { arm: 'right', instruction: 'Pick', command: ['./umi-organize.sh', 'cup', '-y'] },
  };
  let enqueueAttempt = 0;
  fetchMock = async (url, opts = {}) => {
    calls.push({ url, method: opts.method || 'GET', body: opts.body ? JSON.parse(opts.body) : null });
    if (url === '/api/workbench/overview') return { ok: true, json: async () => ({ tasks: [] }) };
    if (url.startsWith('/api/workbench/organize/defaults')) {
      return {
        ok: true,
        json: async () => ({
          task_id: 'cup', raw_path: '/tmp/raw/cup', raw_exists: true, existing: true,
          history: { arm: 'right', arm_label: '右手', instruction: 'Pick', latest_batch: '20261201_001' },
          suggested: { arm: 'right', instruction: 'Pick' },
          run_mode: 'auto', config_path: 'organize.yaml', arm_options: [],
        }),
      };
    }
    if (url === '/api/workbench/organize/preview') return { ok: true, json: async () => ({ id: 'prev_abc123' }) };
    if (url === '/api/workbench/organize/preview/prev_abc123') {
      return { ok: true, json: async () => ({ id: 'prev_abc123', status: 'done', result: previewResult }) };
    }
    if (url === '/api/workbench/jobs') {
      enqueueAttempt += 1;
      if (enqueueAttempt === 1) {
        return { ok: false, status: 400, json: async () => ({ error: '原片目录在扫描预览后发生变化，请重新扫描预览后再提交' }) };
      }
      return { ok: true, status: 201, json: async () => ({ jobs: [{ id: 1, kind: 'organize', status: 'queued' }] }) };
    }
    return { ok: true, json: async () => ({}) };
  };

  let modalContent = null;
  ctx.openModal = content => { modalContent = content; };
  ctx.closeModal = () => {};
  openOrganize('cup');
  for (let i = 0; i < 6; i += 1) await flush();

  const buttons = modalContent.querySelector('footer').querySelectorAll('button');
  const confirmBtn = buttons.at(-1);
  assert.equal(confirmBtn.textContent, '确认归档 1 项', modalContent.textContent);
  confirmBtn.click();
  await flush();

  const postJob = calls.find(c => c.url === '/api/workbench/jobs' && c.method === 'POST');
  assert.equal(postJob.body.preview_id, 'prev_abc123');
  assert.equal(confirmBtn.disabled, true);
  assert.ok(modalContent.textContent.includes('请重新扫描预览'));

  // Re-enabling via fresh preview allows commit
  confirmBtn.disabled = false;
  confirmBtn.click();
  await flush();
  assert.equal(enqueueAttempt, 2);
});

test('running job cancel displays canceling state across badges, lanes, and detail view', async () => {
  const job = {
    id: 7, pipeline_id: 'p1', step_index: 0, kind: 'solve', lane: 'heavy', title: '求解 cup',
    tasks: ['cup'], params: {}, command: ['./umi-solve.sh', 'cup'], status: 'running',
    cancel_requested: true, progress_text: 'solving', progress_done: 1, progress_total: 2,
    exit_code: null, error: '', created_at: '2026-12-13T00:00:00+08:00', started_at: '2026-12-13T00:00:01+08:00',
  };
  assert.equal(jobBadge(job).textContent, '取消中');

  ctx.jobs = [job];
  eventSources.length = 0;
  const host = makeElement('div');
  const dispose = renderJobs(host, 7);
  await flush();
  eventSources.at(-1)?.emit('status', { job });
  await flush();
  assert.ok(host.textContent.includes('正在取消…'));
  assert.ok(host.textContent.includes('取消中'));
  dispose();
});

test('task detail disables OpenPI copy when no_exportable and separates sample sync vs param diffs', async () => {
  const makeTaskPayload = overrides => ({
    id: 'cup',
    arm_label: '右手',
    kits: ['k1'],
    batch_count: 1,
    instruction: 'Pick',
    next_step: 'no_exportable',
    raw: { exists: true, files: 1, unarchived: 0, path: '/tmp/raw/cup' },
    takes: { total: 1, succeeded: 0, local: 0, failed: 0, pending: 0, excluded: 1, attention: 0 },
    dataset: {
      state: 'no_exportable', path: '/tmp/datasets/cup', episodes: 1, exportable: 0,
      exported_at: '2026-12-13T00:00:00+08:00', fps: 15, params_match: false,
      param_diffs: [{ key: 'fps', label: '采样帧率', exported: 15, preset: 30, unit: 'fps' }],
    },
    openpi_snippet: '',
    batches: [{ id: '20261201_001', kit: 'k1', takes: [{ name: 'take_001', status: 'ok', category: 'excluded', excluded: true, excluded_reason: 'bad', quality: {}, suspicious: [], reason: '' }] }],
    jobs: [],
    ...overrides,
  });

  fetchMock = async () => ({ ok: true, json: async () => makeTaskPayload() });
  const root = makeElement('div');
  let dispose = renderTaskDetail(root, 'cup', new URLSearchParams());
  await flush();
  assert.equal(root.textContent.includes('OpenPI 数据集配置'), false);
  assert.ok(root.textContent.includes('无有效样本 · 保留旧 1 条'));
  assert.ok(root.textContent.includes('参数与当前预设不同'));
  const exportBtn = root.querySelector('.head-actions').querySelectorAll('button').find(b => b.textContent === '导出');
  assert.equal(exportBtn.disabled, true);
  dispose();

  const syncedBadge = datasetBadge({ state: 'up_to_date', episodes: 3, params_match: false, param_diffs: [{ label: '采样帧率', exported: 15, preset: 30, unit: 'fps' }], path: '/x' });
  assert.equal(syncedBadge.textContent, '样本已同步 3 条 · 参数不同');
});

test('tasks view counts error/no_exportable in attention chip and keeps filter link on task name', async () => {
  fetchMock = async () => ({
    ok: true,
    json: async () => ({
      roots: { data: '/tmp/data' },
      totals: { tasks: 1, other_tasks: 0, raw_unarchived: 0, total: 1, succeeded: 0, failed: 0, pending: 0, attention: 0, episodes: 1, stale_datasets: 0 },
      tasks: [{
        id: 'broken_task',
        arm_label: '右手',
        instruction: '',
        batch_count: 1,
        next_step: 'error',
        last_activity: '2026-12-13T00:00:00+08:00',
        raw: { exists: false, files: 0, unarchived: 0 },
        takes: { total: 1, succeeded: 0, local: 0, failed: 0, pending: 0, excluded: 0, attention: 0 },
        dataset: { state: 'error', error: 'corrupt json' },
      }],
    }),
  });
  const root = makeElement('div');
  const dispose = renderTasks(root, new URLSearchParams('filter=attention'));
  await flush();
  const attentionChip = root.querySelectorAll('.chip').find(el => el.textContent.startsWith('需关注'));
  assert.equal(attentionChip.textContent, '需关注1');
  const nameLink = root.querySelector('.task-name');
  assert.equal(nameLink.attrs.href, '#/task/broken_task?filter=attention');
  dispose();
});

test('solve command reflects chained export and export modal recommends --full on param diffs', async () => {
  let modalContent = null;
  ctx.openModal = content => { modalContent = content; };
  ctx.closeModal = () => {};

  openSolve(['cup/20261201_001/take_001']);
  const checkboxes = modalContent.querySelectorAll('input').filter(el => el.attrs.type === 'checkbox');
  const chainExport = checkboxes.at(-1);
  chainExport.checked = true;
  chainExport.dispatch('change');
  assert.ok(modalContent.querySelector('.command').textContent.includes('&& ./umi-export.sh cup'));

  openExport(['cup'], { paramDiffNote: '采样帧率：15 fps（当前预设 30 fps）', recommendFull: true });
  const fullBox = modalContent.querySelectorAll('input').find(el => el.attrs.type === 'checkbox');
  assert.equal(fullBox.checked, true);
  assert.ok(modalContent.querySelector('.command').textContent.includes('--full'));
  assert.ok(modalContent.textContent.includes('采样帧率'));
});

test('jobs view shows re-preview action for failed organize job and supports log filtering', async () => {
  const job = {
    id: 11, pipeline_id: 'p2', step_index: 0, kind: 'organize', lane: 'light', title: '归档 cup',
    tasks: ['cup'], params: {}, command: ['./umi-organize.sh', 'cup', '-y'], status: 'failed',
    cancel_requested: false, progress_text: '', progress_done: null, progress_total: null,
    exit_code: 1, error: '退出码 1', created_at: '2026-12-13T00:00:00+08:00', started_at: '2026-12-13T00:00:01+08:00',
  };
  ctx.jobs = [job];
  eventSources.length = 0;
  const host = makeElement('div');
  const dispose = renderJobs(host, 11);
  await flush();
  eventSources.at(-1)?.emit('status', { job, pipeline: [job] });
  eventSources.at(-1)?.emit('log', { offset: 30, text: 'INFO ok\nERROR bad frame\n' });
  await flush();
  assert.ok(host.textContent.includes('重新归档预览'));
  const logFilter = host.querySelectorAll('input').find(el => (el.attrs.placeholder || '').includes('过滤日志'));
  logFilter.value = 'ERROR';
  logFilter.dispatch('input');
  const terminal = host.querySelector('.terminal');
  assert.ok(terminal.textContent.includes('ERROR bad frame'));
  assert.equal(terminal.textContent.includes('INFO ok'), false);
  dispose();
});
