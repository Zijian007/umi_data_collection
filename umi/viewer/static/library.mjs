export async function api(url, options = {}) {
  const response = await fetch(url, {cache: 'no-store', ...options});
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || `读取失败（${response.status}）`);
  return body;
}
export function apiPost(url, payload) {
  return api(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
}
export function recordingLabel(name) {
  const match = name.match(/VID_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/);
  return match ? `${match[1]}.${match[2]}.${match[3]} · ${match[4]}:${match[5]}:${match[6]}` : name;
}

export function createLibrary({search, count, list, root, refreshButton, filters = null, onSelect, onError}) {
  let catalog = [];
  let active = null;
  let statusFilter = 'all';

  function updateFilterCounts() {
    if (!filters) return;
    const total = catalog.length;
    const excludedCount = catalog.filter(entry => Boolean(entry.excluded)).length;
    const counts = {all: total, active: total - excludedCount, excluded: excludedCount};
    for (const [key, value] of Object.entries(counts)) {
      const node = filters.querySelector(`[data-filter-count="${key}"]`);
      if (node) node.textContent = String(value);
    }
    for (const button of filters.querySelectorAll('[data-filter]')) {
      button.classList.toggle('active', button.dataset.filter === statusFilter);
    }
  }

  function render() {
    const query = search.value.trim().toLowerCase();
    updateFilterCounts();
    const entries = catalog.filter(entry => {
      if (statusFilter === 'active' && entry.excluded) return false;
      if (statusFilter === 'excluded' && !entry.excluded) return false;
      return `${entry.name} ${entry.serial || ''} ${entry.path}`.toLowerCase().includes(query);
    });
    count.textContent = catalog.length;
    list.replaceChildren();
    if (!entries.length) {
      const empty = list.ownerDocument.createElement('p'); empty.className = 'empty-list';
      empty.textContent = query
        ? '没有匹配的录像。'
        : statusFilter === 'excluded'
          ? '当前没有已排除的录像。'
          : statusFilter === 'active' && catalog.length
            ? '当前所有录像均已标记排除，可切换到「已排除」查看或恢复。'
            : '还没有可查看的轨迹。先运行 ./umi-solve.sh 处理任务，再刷新此列表。';
      list.append(empty); return;
    }
    for (const [index, entry] of entries.entries()) {
      const button = list.ownerDocument.createElement('button');
      button.className = `recording-item${active === entry.id ? ' active' : ''}${entry.excluded ? ' excluded' : ''}`;
      button.setAttribute('aria-current', active === entry.id ? 'true' : 'false'); button.title = entry.reason || entry.path; button.disabled = entry.available === false;
      const top = list.ownerDocument.createElement('span'); top.className = 'record-index';
      const parts = String(entry.name || '').split('/').filter(Boolean);
      const title = list.ownerDocument.createElement('span');
      title.textContent = parts.length > 1 ? parts[parts.length - 1] : `#${String(index + 1).padStart(2, '0')}`;
      const rightMeta = list.ownerDocument.createElement('span'); rightMeta.className = 'record-index-meta';
      if (entry.excluded) {
        const tag = list.ownerDocument.createElement('em'); tag.className = 'excluded-tag'; tag.textContent = '已排除';
        rightMeta.append(tag);
      }
      const status = list.ownerDocument.createElement('i'); status.className = `item-status${['failed', 'rejected_preflight', 'incomplete'].includes(entry.status) ? ' failed' : ''}`;
      rightMeta.append(status);
      top.append(title, rightMeta);
      const name = list.ownerDocument.createElement('strong'); name.textContent = recordingLabel(entry.name);
      const labels = {pending:'待处理', incomplete:'待补齐', failed:'求解失败', rejected_preflight:'原片检查未通过', ok:'已完成', skipped:'已完成', local_ok:'仅局部排障（不导出）', local_skipped:'仅局部排障（不导出）'};
      const sub = list.ownerDocument.createElement('small'); sub.textContent = `${entry.serial || '类型未知'}  /  ${Number.isFinite(entry.duration) ? entry.duration.toFixed(1) + ' s' : '时长未知'}  /  ${entry.rows ?? '—'} 帧 / ${labels[entry.status] || entry.status}`;
      if (entry.published && !entry.current) {
        const run = entry.published.run.split('/').pop();
        sub.textContent += ` · 显示上次发布 ${run}`;
        button.title = [entry.attempt?.reason, entry.published.path].filter(Boolean).join(' · ');
      }
      button.append(top, name, sub); button.addEventListener('click', () => onSelect(entry.id)); list.append(button);
    }
  }
  async function refresh(initial = false) {
    refreshButton.disabled = true;
    try {
      const result = await api('/api/recordings');
      catalog = result.recordings;
      root.textContent = result.root;
      root.title = result.root;
      render();
      if (initial && catalog.length) {
        const requested = new URL(location.href).searchParams.get('recording');
        const query = search.value.trim().toLowerCase();
        const available = catalog.filter(item => item.available !== false);
        // 预填了搜索词（如工作台 ?task=）时，默认选中搜索结果里的第一条，而不是全库第一条。
        const visible = query ? available.filter(item => `${item.name} ${item.serial || ''} ${item.path}`.toLowerCase().includes(query)) : available;
        const entry = available.find(item => item.id === requested)
          || visible.find(item => !item.excluded)
          || visible[0]
          || available.find(item => !item.excluded)
          || available[0];
        if (entry) await onSelect(entry.id);
      }
    } catch (error) { onError(error.message); }
    finally { refreshButton.disabled = false; }
  }

  function updateEntry(id, patch) {
    const entry = catalog.find(item => item.id === id);
    if (!entry) return;
    Object.assign(entry, patch);
    render();
  }

  function setStatusFilter(next) {
    if (!['all', 'active', 'excluded'].includes(next)) return;
    statusFilter = next;
    render();
  }

  if (filters) {
    for (const button of filters.querySelectorAll('[data-filter]')) {
      button.addEventListener('click', () => setStatusFilter(button.dataset.filter));
    }
  }
  refreshButton.addEventListener('click', () => refresh());
  search.addEventListener('input', render);
  return {refresh, setActive(id) { active = id; render(); }, updateEntry, setStatusFilter};
}
