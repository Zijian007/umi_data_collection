// 极小的 DOM 与请求工具：所有文本都经 textContent 写入，杜绝 HTML 注入。

export async function api(url, options = {}) {
  const response = await fetch(url, { cache: 'no-store', ...options });
  let body = {};
  try { body = await response.json(); } catch { body = {}; }
  if (!response.ok) throw new Error(body.error || `请求失败（${response.status}）`);
  return body;
}

export function post(url, payload = {}) {
  return api(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
}

export function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === 'class') node.className = value;
    else if (key === 'dataset') Object.assign(node.dataset, value);
    else if (key.startsWith('on') && typeof value === 'function') node.addEventListener(key.slice(2), value);
    else if (key === 'style' && typeof value === 'object') Object.assign(node.style, value);
    else if (value === true) node.setAttribute(key, '');
    else node.setAttribute(key, String(value));
  }
  append(node, children);
  return node;
}

function append(node, children) {
  for (const child of children.flat(Infinity)) {
    if (child === undefined || child === null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

export function fmtNumber(value, digits = 2, unit = '') {
  return Number.isFinite(value) ? `${value.toFixed(digits)}${unit}` : '—';
}

export function fmtTime(iso) {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  const pad = n => String(n).padStart(2, '0');
  return `${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

export function fmtDuration(startIso, endIso) {
  if (!startIso) return '—';
  const seconds = Math.max(0, ((endIso ? new Date(endIso) : new Date()) - new Date(startIso)) / 1000);
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ${String(Math.round(seconds % 60)).padStart(2, '0')}s`;
  return `${Math.floor(minutes / 60)}h ${String(minutes % 60).padStart(2, '0')}m`;
}

export function shellJoin(parts) {
  return parts.map(part => (/^[\w@%+=:,./-]+$/.test(part) ? part : `'${part.replaceAll("'", "'\\''")}'`)).join(' ');
}

export function displayCommand(command, repoRoot) {
  const parts = command.map(part => (repoRoot && part.startsWith(`${repoRoot}/`) ? `./${part.slice(repoRoot.length + 1)}` : part));
  return shellJoin(parts);
}

export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = h('textarea', { style: { position: 'fixed', opacity: '0' } }, text);
    document.body.append(area); area.select();
    const ok = document.execCommand('copy');
    area.remove();
    return ok;
  }
}

export const JOB_STATUS = {
  queued: ['排队中', 'muted'], running: ['运行中', 'info'], succeeded: ['成功', 'ok'],
  partial: ['部分失败', 'warn'], failed: ['失败', 'bad'], cancelled: ['已取消', 'muted'],
};
export const JOB_KIND = { organize: '归档', solve: '求解', export: '导出' };

export function badge(text, tone = 'muted', title = '') {
  return h('span', { class: `badge ${tone}`, title: title || null }, text);
}

export function jobBadge(job) {
  const [label, tone] = JOB_STATUS[job.status] || [job.status, 'muted'];
  return badge(job.cancel_requested && job.status === 'running' ? '取消中' : label, tone);
}

export function fill(node, ...children) {
  node.replaceChildren();
  append(node, children);
  return node;
}

export function commandBox(getText, { label = '等价命令', onCopy = null } = {}) {
  const code = h('code', { class: 'command' });
  const refresh = () => { code.textContent = typeof getText === 'function' ? getText() : getText; };
  refresh();
  const copyBtn = h('button', {
    type: 'button',
    class: 'btn small ghost',
    onclick: async () => {
      const ok = await copyText(code.textContent);
      onCopy?.(ok);
    },
  }, '复制命令');
  return {
    node: h('div', { class: 'command-box' },
      h('div', { class: 'command-head' }, h('span', { class: 'eyebrow' }, label), copyBtn),
      code),
    refresh,
  };
}
