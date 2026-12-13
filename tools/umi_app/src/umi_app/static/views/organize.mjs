import {api, h, fill, post, badge, fmtNumber, displayCommand, commandBox} from '../api.mjs';
import {ctx} from '../app.mjs';
import {dialogShell, enqueue} from './actions.mjs';

export function openOrganize(initialTask) {
  const state = {task: initialTask, defaults: null, preview: null, polling: null, closed: false};
  const quickArea = h('div', {class: 'quick-picks'});
  const formArea = h('div', {});
  const previewArea = h('div', {});
  const taskInput = h('input', {class: 'input', list: 'raw-dirs', placeholder: '输入 raw/ 下的任务目录名，或点下方快捷选择',
    value: initialTask || ''});
  const rawList = h('datalist', {id: 'raw-dirs'});
  const shell = dialogShell(
    '归档原片',
    '扫描 raw/<任务> → 预览分批计划与异常 → 确认后由作业队列执行 umi-organize.sh（SHA-256 校验复制，源文件不改动）。',
    [
      h('div', {class: 'field row'}, h('label', {}, '任务'), taskInput, rawList,
        h('button', {type: 'button', class: 'btn', onclick: () => loadDefaults()}, '读取')),
      quickArea, formArea, previewArea,
    ],
    [h('button', {type: 'button', class: 'btn ghost', onclick: () => ctx.closeModal()}, '关闭')],
  );
  const footer = shell.querySelector('footer');
  ctx.openModal(shell, {wide: true, onClose: () => { state.closed = true; clearTimeout(state.polling); }});

  taskInput.addEventListener('change', () => loadDefaults());
  taskInput.addEventListener('keydown', event => {
    if (event.key === 'Enter') { event.preventDefault(); loadDefaults(); }
  });

  api('/api/workbench/overview').then(data => {
    const candidates = data.tasks.filter(task => task.raw.exists)
      .sort((a, b) => b.raw.unarchived - a.raw.unarchived || a.id.localeCompare(b.id));
    fill(rawList, ...candidates.map(task => h('option', {value: task.id},
      task.raw.unarchived ? `未归档 ${task.raw.unarchived} 段` : `${task.raw.files} 段，均已归档`)));
    if (candidates.length && !initialTask) {
      fill(quickArea, h('span', {class: 'muted small'}, 'raw/ 目录：'),
        ...candidates.slice(0, 8).map(task => h('button', {
          type: 'button',
          class: `pick-chip ${task.raw.unarchived ? 'warn' : ''}`,
          onclick: () => { taskInput.value = task.id; loadDefaults({autoPreview: task.batch_count > 0}); },
        }, task.id, task.raw.unarchived ? badge(`未归档 ${task.raw.unarchived}`, 'warn')
          : h('small', {class: 'muted'}, ` ${task.raw.files} 段`))));
    }
  }).catch(() => {});
  if (initialTask) loadDefaults({autoPreview: true});

  async function loadDefaults({autoPreview = false} = {}) {
    const task = taskInput.value.trim();
    if (!task) return;
    clearTimeout(state.polling);
    state.task = task;
    state.preview = null;
    fill(previewArea);
    fill(footer, h('button', {type: 'button', class: 'btn ghost', onclick: () => ctx.closeModal()}, '关闭'));
    fill(formArea, h('p', {class: 'muted'}, '正在读取任务历史…'));
    try {
      state.defaults = await api(`/api/workbench/organize/defaults?task=${encodeURIComponent(task)}`);
      renderForm();
      if (autoPreview && state.defaults.existing && state.defaults.raw_exists && state.defaults.run_mode === 'auto') {
        startPreview(null, null);
      }
    } catch (error) {
      fill(formArea, h('p', {class: 'error-text'}, error.message));
    }
  }

  let scanBtn = null;
  let markPreviewStale = null;
  function renderForm() {
    const d = state.defaults;
    const items = [];
    if (!d.raw_exists) items.push(h('p', {class: 'error-text'}, `原片目录不存在：${d.raw_path}（请先把 SD 卡原片拷入该目录）`));
    if (d.run_mode !== 'auto') items.push(h('p', {class: 'error-text'}, `${d.config_path} 的 run.mode 为 ${d.run_mode}，工作台归档需要 auto 模式。`));
    let armSelect = null;
    let instruction = null;
    if (d.existing) {
      items.push(h('div', {class: 'inherit'},
        h('div', {}, h('span', {class: 'eyebrow'}, '补采 · 自动继承历史批次', d.history.latest_batch ? ` ${d.history.latest_batch}` : ''),
          h('p', {}, h('b', {}, d.history.arm_label || '未知手别'), ' · ', d.history.instruction || '（历史批次未记录指令）'))));
    } else {
      const onParamEdit = () => markPreviewStale?.();
      armSelect = h('div', {class: 'segmented'}, d.arm_options.map(option => h('label', {title: option.kits.join('、') || '未找到套件'},
        h('input', {type: 'radio', name: 'arm', value: option.value, checked: d.suggested.arm === option.value, onchange: onParamEdit}),
        h('span', {}, option.label, h('small', {}, ` ${option.kits.length} 套件`)))));
      instruction = h('textarea', {class: 'input', rows: 2, placeholder: '英文任务指令，例如 Pick up the drink and drop it into the basket.',
        oninput: onParamEdit}, d.suggested.instruction || '');
      items.push(h('p', {class: 'note'}, '新任务：请确认手别与任务指令（仅本次归档写入该批次的 collection.yaml，不会修改仓库根目录的 organize.yaml）。'),
        h('div', {class: 'field row'}, h('label', {}, '手别'), armSelect),
        h('div', {class: 'field'}, h('label', {}, '任务指令'), instruction));
    }
    scanBtn = h('button', {type: 'button', class: `btn ${state.preview ? 'ghost' : 'primary'}`,
      disabled: !d.raw_exists || d.run_mode !== 'auto',
      onclick: () => startPreview(armSelect?.querySelector('input:checked')?.value || null, instruction?.value.trim() || null)},
    state.preview ? '重新扫描' : '扫描预览');
    items.push(h('div', {class: 'actions-line'}, scanBtn));
    fill(formArea, ...items);
  }

  async function startPreview(arm, instruction) {
    if (!state.defaults.existing && (!arm || !instruction)) {
      ctx.toast('新任务需要选择手别并填写任务指令', 'bad');
      return;
    }
    if (scanBtn) scanBtn.disabled = true;
    fill(previewArea, progressBlock({done: 0, total: 0, message: '正在启动扫描…'}));
    try {
      const started = await post('/api/workbench/organize/preview', {task: state.task, arm, instruction});
      poll(started.id);
    } catch (error) {
      if (scanBtn) scanBtn.disabled = false;
      fill(previewArea, h('p', {class: 'error-text'}, error.message));
    }
  }

  async function poll(id) {
    if (state.closed) return;
    try {
      const current = await api(`/api/workbench/organize/preview/${id}`);
      if (current.status === 'running') {
        fill(previewArea, progressBlock(current.progress));
        state.polling = setTimeout(() => poll(id), 600);
      } else if (current.status === 'failed') {
        if (scanBtn) scanBtn.disabled = false;
        fill(previewArea, h('p', {class: 'error-text'}, `预览失败：${current.error}`));
      } else {
        state.preview = current.result;
        if (scanBtn) {
          scanBtn.disabled = false;
          scanBtn.className = 'btn ghost';
          scanBtn.textContent = '重新扫描';
        }
        renderPreview();
      }
    } catch (error) {
      if (scanBtn) scanBtn.disabled = false;
      fill(previewArea, h('p', {class: 'error-text'}, error.message));
    }
  }

  function progressBlock(progress) {
    const percent = progress.total ? Math.round((100 * progress.done) / progress.total) : null;
    return h('div', {class: 'progress-block'},
      h('div', {class: 'progress'}, h('i', {style: {width: `${percent ?? 8}%`}, class: percent === null ? 'indeterminate' : ''})),
      h('small', {class: 'muted'}, progress.total ? `[${progress.done}/${progress.total}] ` : '', progress.message || '扫描中…'));
  }

  function renderPreview() {
    const p = state.preview;
    const warnings = [];
    if (p.warnings.invalid_format.length) {
      warnings.push(h('div', {class: 'alert bad'}, h('b', {}, `${p.warnings.invalid_format.length} 段原片格式不符 X3 360 4K60，将自动跳过（原文件保留）`),
        h('ul', {}, p.warnings.invalid_format.map(item => h('li', {}, `${item.name}${item.serial ? ` [${item.serial}]` : ''}：${item.reason}`)))));
    }
    if (p.warnings.other_kit.length) {
      warnings.push(h('div', {class: 'alert warn'}, h('b', {}, '以下相机不属于当前手别的套件，本次跳过'),
        h('ul', {}, p.warnings.other_kit.map(item => h('li', {}, `${item.serial}（${item.count} 段）→ `,
          item.suggested_kits.length ? `可用套件：${item.suggested_kits.join('、')}` : 'hardware/kits/ 中尚未登记')))));
    }
    if (p.scan.errors.length) warnings.push(h('div', {class: 'alert bad'}, h('b', {}, `扫描异常 ${p.scan.errors.length} 个`),
      h('ul', {}, p.scan.errors.map(item => h('li', {}, item)))));
    const batches = p.batches.map(batch => h('details', {class: 'batch-plan', open: p.batches.length <= 2},
      h('summary', {}, h('b', {}, batch.batch_id), ` · ${batch.kit || '混合套件'} · ${batch.take_count} 个 take`,
        batch.ready ? badge('可提交', 'ok') : badge('有问题', 'bad')),
      batch.clock_offset_s !== null && batch.clock_offset_s !== undefined
        ? h('p', {class: 'muted'}, `右手相机比左手相机的文件名时间${batch.clock_offset_s >= 0 ? '晚' : '早'} ${Math.abs(batch.clock_offset_s).toFixed(1)}s，已按此换算采集顺序`) : null,
      batch.single_arm_takes.length ? h('p', {class: 'warn-text'}, `${batch.single_arm_takes.length} 个 take 找不到另一只手，将按单手提交：${batch.single_arm_takes.join('、')}`) : null,
      batch.pairing_problem ? h('p', {class: 'error-text'}, `左右手配对：${batch.pairing_problem}`) : null,
      batch.errors.length ? h('div', {class: 'alert bad'}, h('ul', {}, batch.errors.map(item => h('li', {}, `${item.name}：${item.errors.join('；')}`)))) : null,
      h('table', {class: 'grid compact'}, h('tbody', {}, batch.items.map(item => h('tr', {},
        h('td', {class: 'nowrap'}, item.kind === 'map' ? badge('建图', 'info') : null, ' ', item.label),
        h('td', {}, item.members.map(member => h('div', {}, h('b', {}, member.arm || '共享'), ` ${member.file} `,
          h('span', {class: 'muted'}, fmtNumber(member.duration_s, 1, 's')))))))))));
    const chainSolve = h('input', {type: 'checkbox'});
    const chainExport = h('input', {type: 'checkbox'});
    const scanLine = `发现 ${p.scan.discovered} 段 · 待归档 ${p.scan.indexed} · 已归档跳过 ${p.scan.archived}`
      + (p.scan.duplicates ? ` · 重复副本 ${p.scan.duplicates}` : '');
    const inherited = p.task.inherited_from_batch ? `（继承自 ${p.task.inherited_from_batch}）` : '';
    const cmdControl = p.can_commit
      ? commandBox(() => {
        const extra = chainExport.checked ? ['--export'] : (chainSolve.checked ? ['--solve'] : []);
        return displayCommand([...p.commit.command, ...extra], ctx.repoRoot);
      }, {onCopy: ok => ctx.toast(ok ? '已复制命令' : '复制失败', ok ? 'ok' : 'bad')})
      : null;
    chainExport.addEventListener('change', () => {
      if (chainExport.checked) chainSolve.checked = true;
      cmdControl?.refresh();
    });
    chainSolve.addEventListener('change', () => {
      if (!chainSolve.checked) chainExport.checked = false;
      cmdControl?.refresh();
    });
    const cmdBox = cmdControl?.node || null;
    const staleNotice = h('div', {class: 'alert warn', hidden: true},
      h('b', {}, '手别或任务指令已修改，当前预览已过期，请点击「重新扫描」后再提交。'));
    fill(previewArea,
      staleNotice,
      h('div', {class: 'preview-summary'},
        h('div', {}, h('span', {class: 'eyebrow'}, '扫描结果'), h('p', {}, scanLine)),
        h('div', {}, h('span', {class: 'eyebrow'}, `手别 · 指令${inherited}`), h('p', {}, h('b', {}, p.task.arm_label || '—'), ' · ', p.task.instruction || '—')),
        h('div', {}, h('span', {class: 'eyebrow'}, '候选套件'), h('p', {class: 'muted'}, p.task.kits.join('、')))),
      ...warnings,
      p.batches.length ? h('div', {class: 'batch-plans'}, batches) : h('p', {class: 'empty'}, p.blocked_reason || '没有待归档的新原片'),
      p.can_commit ? h('div', {class: 'chain'}, h('span', {class: 'eyebrow'}, '归档完成后自动串联'),
        h('label', {class: 'check-line'}, chainSolve, h('span', {}, '求解该任务（增量）')),
        h('label', {class: 'check-line'}, chainExport, h('span', {}, '再导出数据集'))) : null,
      cmdBox);
    const totalItems = p.batches.reduce((sum, batch) => sum + batch.items.length, 0);
    const confirm = h('button', {type: 'button', class: 'btn primary', disabled: !p.can_commit, onclick: async () => {
      confirm.disabled = true;
      try {
        const then = [chainSolve.checked ? 'solve' : null, chainExport.checked ? 'export' : null].filter(Boolean);
        await enqueue({
          action: 'organize',
          preview_id: p.preview_id,
          task: p.task.id,
          arm: p.commit.arm,
          instruction: p.commit.instruction,
          then,
        }, then.length ? '已加入归档串联作业' : '已加入归档队列');
        ctx.closeModal();
      } catch (error) {
        ctx.toast(error.message, 'bad');
        const stale = error.message.includes('重新扫描预览');
        if (stale) previewArea.prepend(h('div', {class: 'alert bad'}, h('b', {}, error.message)));
        confirm.disabled = stale;
      }
    }}, p.can_commit ? `确认归档 ${totalItems} 项` : '无需提交');
    markPreviewStale = () => {
      staleNotice.hidden = false;
      confirm.disabled = true;
      if (scanBtn) scanBtn.className = 'btn primary';
    };
    fill(footer, h('button', {type: 'button', class: 'btn ghost', onclick: () => ctx.closeModal()}, p.can_commit ? '取消' : '关闭'), confirm);
  }
}
