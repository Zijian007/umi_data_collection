import {api, h, fill, fmtDuration, JOB_KIND} from './api.mjs';
import {renderTasks} from './views/tasks.mjs';
import {renderTaskDetail} from './views/task_detail.mjs';
import {renderJobs} from './views/jobs.mjs';
import {renderViewer} from './views/viewer.mjs';
import {renderSettings} from './views/settings.mjs';

const view = document.getElementById('view');
const modal = document.getElementById('modal');
const modalBody = document.getElementById('modal-body');
const listeners = new Set();
const jobListListeners = new Set();
let disposeView = null;
let lastFinishedSignature = null;
let consecutiveJobFailures = 0;

export const ctx = {
  repoRoot: '',
  roots: null,
  jobs: [],
  offline: false,
  viewState: { taskDetail: {} },
  toast(message, tone = 'ok', action = null) {
    const node = h('div', {class: `toast ${tone}`},
      h('span', {class: 'toast-msg'}, message),
      action ? h('button', {
        type: 'button',
        class: 'btn small toast-btn',
        onclick: () => { node.remove(); action.onclick(); },
      }, action.label) : null);
    document.getElementById('toasts').append(node);
    const ms = action ? 7500 : 4500;
    setTimeout(() => node.classList.add('leaving'), ms - 500);
    setTimeout(() => node.remove(), ms);
  },
  openModal(content, {wide = false, onClose = null} = {}) {
    fill(modalBody, content);
    modal.classList.toggle('wide', wide);
    modal.onclose = () => { fill(modalBody); onClose?.(); };
    if (!modal.open) modal.showModal();
  },
  closeModal() { if (modal.open) modal.close(); },
  navigate(hash) { location.hash = hash; },
  onJobsChanged(callback) { listeners.add(callback); return () => listeners.delete(callback); },
  onJobsUpdated(callback) { jobListListeners.add(callback); return () => jobListListeners.delete(callback); },
  async refreshJobs() {
    try {
      const {jobs} = await api('/api/workbench/jobs?limit=60');
      const reconnected = ctx.offline;
      consecutiveJobFailures = 0;
      ctx.offline = false;
      ctx.jobs = jobs;
      renderLanes(jobs);
      jobListListeners.forEach(callback => callback(jobs));
      const signature = jobs.filter(job => ['succeeded', 'partial', 'failed', 'cancelled'].includes(job.status))
        .map(job => `${job.id}:${job.status}`).join(',');
      if (reconnected || (lastFinishedSignature !== null && signature !== lastFinishedSignature)) {
        listeners.forEach(callback => callback(jobs));
      }
      lastFinishedSignature = signature;
    } catch {
      consecutiveJobFailures += 1;
      if (consecutiveJobFailures >= 2 && !ctx.offline) {
        ctx.offline = true;
        renderLanes(ctx.jobs);
      }
    }
  },
};

modal.addEventListener('click', event => { if (event.target === modal) modal.close(); });

function renderLanes(jobs) {
  const running = jobs.filter(job => job.status === 'running');
  const queued = jobs.filter(job => job.status === 'queued').length;
  const badgeNode = document.getElementById('nav-active');
  badgeNode.hidden = running.length + queued === 0;
  badgeNode.textContent = String(running.length + queued);
  const lane = (name, label) => {
    const job = running.find(item => item.lane === name);
    const percent = job && job.progress_total ? Math.round((100 * job.progress_done) / job.progress_total) : null;
    return h('a', {class: `lane ${job ? 'busy' : 'idle'}`, href: job ? `#/jobs/${job.id}` : '#/jobs',
      title: job ? job.progress_text : `${label}空闲`},
      h('span', {class: 'lane-dot'}), h('b', {}, label),
      job ? h('span', {class: 'lane-text'}, `${job.cancel_requested ? '取消中 ' : ''}${JOB_KIND[job.kind]} ${job.tasks.join('、')}`,
        percent !== null ? ` · ${percent}%` : '', ` · ${fmtDuration(job.started_at)}`) : h('span', {class: 'lane-text'}, '空闲'));
  };
  fill(document.getElementById('lanes'),
    ctx.offline ? h('span', {class: 'lane offline', title: '无法连接工作台服务，正在自动重试'},
      h('span', {class: 'lane-dot'}), h('b', {}, '连接断开'), h('span', {class: 'lane-text'}, '重连中…')) : null,
    lane('heavy', '求解车道'), lane('light', '归档/导出车道'),
    queued ? h('span', {class: 'lane-queue'}, `排队 ${queued}`) : null);
}

function route() {
  const raw = location.hash.replace(/^#/, '') || '/';
  const [path, query = ''] = raw.split('?');
  const params = new URLSearchParams(query);
  const parts = path.split('/').filter(Boolean).map(decodeURIComponent);
  disposeView?.();
  disposeView = null;
  ctx.closeModal();
  let nav = 'tasks';
  if (parts[0] === 'task' && parts[1]) disposeView = renderTaskDetail(view, parts[1], params);
  else if (parts[0] === 'jobs') { nav = 'jobs'; disposeView = renderJobs(view, parts[1] ? Number(parts[1]) : null); }
  else if (parts[0] === 'viewer') { nav = 'viewer'; disposeView = renderViewer(view, params); }
  else if (parts[0] === 'settings') { nav = 'settings'; disposeView = renderSettings(view); }
  else disposeView = renderTasks(view, params);
  document.querySelectorAll('[data-nav]').forEach(link => link.classList.toggle('active', link.dataset.nav === nav));
  document.body.classList.toggle('viewer-route', nav === 'viewer');
  window.scrollTo(0, 0);
}

window.addEventListener('hashchange', route);
window.addEventListener('message', event => {
  if (event.origin !== location.origin || event.data?.type !== 'umi-viewer-exclusion-changed') return;
  ctx.toast(event.data.excluded ? '已排除：重新导出后该 take 将从数据集移除' : '已恢复：重新导出后该 take 将加入数据集',
    event.data.excluded ? 'warn' : 'ok');
  listeners.forEach(callback => callback(ctx.jobs));
});

(async () => {
  try {
    const report = await api('/api/workbench/settings');
    ctx.repoRoot = report.repo_root;
    ctx.roots = report.roots;
  } catch { /* 配置读取失败不阻塞页面 */ }
  await ctx.refreshJobs();
  setInterval(() => ctx.refreshJobs(), 2500);
  route();
})();
