import {h, post, shellJoin, commandBox} from '../api.mjs';
import {ctx} from '../app.mjs';

export async function enqueue(payload, successText) {
  const {jobs} = await post('/api/workbench/jobs', payload);
  ctx.toast(`${successText}（作业 #${jobs.map(job => job.id).join(' → #')}）`, 'ok', {
    label: '查看日志 →',
    onclick: () => ctx.navigate(`#/jobs/${jobs[0].id}`),
  });
  ctx.refreshJobs();
  return jobs;
}

export function dialogShell(title, subtitle, body, actions) {
  return h('form', {class: 'dialog', method: 'dialog', onsubmit: event => event.preventDefault()},
    h('header', {}, h('div', {}, h('h2', {}, title), subtitle ? h('p', {class: 'sub'}, subtitle) : null),
      h('button', {type: 'button', class: 'icon-btn', onclick: () => ctx.closeModal(), 'aria-label': '关闭'}, '×')),
    h('div', {class: 'dialog-body'}, body),
    h('footer', {}, actions));
}

export function openSolve(targets, {title = null, note = null} = {}) {
  const jobs = h('input', {type: 'number', min: 1, max: 256, placeholder: '默认（runtime.yaml）', class: 'input narrow'});
  const force = h('input', {type: 'checkbox'});
  const chainExport = h('input', {type: 'checkbox'});
  const error = h('p', {class: 'error-text', hidden: true});
  const exportTasks = [...new Set(targets.map(target => target.split('/')[0]))].sort();
  const command = commandBox(() => {
    const solveCmd = shellJoin(['./umi-solve.sh',
      ...targets.map(target => (target.includes('/') && ctx.roots ? `${ctx.roots.tasks}/${target}` : target)),
      ...(jobs.value ? ['--jobs', jobs.value] : []), ...(force.checked ? ['--force'] : [])]);
    return chainExport.checked ? `${solveCmd} && ${shellJoin(['./umi-export.sh', ...exportTasks])}` : solveCmd;
  }, {onCopy: ok => ctx.toast(ok ? '已复制命令' : '复制失败', ok ? 'ok' : 'bad')});
  jobs.addEventListener('input', command.refresh);
  force.addEventListener('change', command.refresh);
  chainExport.addEventListener('change', command.refresh);
  const submit = h('button', {type: 'submit', class: 'btn primary', onclick: async () => {
    submit.disabled = true;
    try {
      await enqueue({action: 'solve', targets, jobs: jobs.value ? Number(jobs.value) : null, force: force.checked,
        then: chainExport.checked ? ['export'] : []}, chainExport.checked ? '已加入求解→导出串联作业' : '已加入求解队列');
      ctx.closeModal();
    } catch (failure) {
      error.hidden = false; error.textContent = failure.message; submit.disabled = false;
    }
  }}, '加入求解队列');
  ctx.openModal(dialogShell(title || '轨迹求解', '增量执行：已成功的 take 自动复用，失败与新增的 take 重新求解；求解车道严格串行。',
    [
      h('div', {class: 'field'}, h('label', {}, '目标'), h('div', {class: 'tags'}, targets.map(target => h('span', {class: 'tag'}, target)))),
      note ? h('p', {class: 'note'}, note) : null,
      h('div', {class: 'field row'}, h('label', {}, '并行 take 数 --jobs'), jobs),
      h('label', {class: 'check-line'}, force, h('span', {}, '强制重算 --force'), h('small', {class: 'muted'}, '沿实际路径重新计算同步、地图与轨迹（较慢）')),
      h('label', {class: 'check-line'}, chainExport, h('span', {}, '完成后增量导出所属任务'), h('small', {class: 'muted'}, '部分 take 失败时仍导出已成功的结果')),
      command.node, error,
    ],
    [h('button', {type: 'button', class: 'btn ghost', onclick: () => ctx.closeModal()}, '取消'), submit]));
}

export function openExport(tasks, {paramDiffNote = '', recommendFull = false} = {}) {
  const full = h('input', {type: 'checkbox', checked: recommendFull});
  const error = h('p', {class: 'error-text', hidden: true});
  const command = commandBox(() => shellJoin(['./umi-export.sh', ...tasks, ...(full.checked ? ['--full'] : [])]),
    {onCopy: ok => ctx.toast(ok ? '已复制命令' : '复制失败', ok ? 'ok' : 'bad')});
  full.addEventListener('change', command.refresh);
  const submit = h('button', {type: 'submit', class: 'btn primary', onclick: async () => {
    submit.disabled = true;
    try {
      await enqueue({action: 'export', tasks, full: full.checked}, '已加入导出队列');
      ctx.closeModal();
    } catch (failure) {
      error.hidden = false; error.textContent = failure.message; submit.disabled = false;
    }
  }}, '加入导出队列');
  ctx.openModal(dialogShell('导出 LeRobot 数据集', '每个任务分别增量导出至 datasets/<任务名>：自动跳过已排除 take，复用未变更的视频编码。',
    [
      h('div', {class: 'field'}, h('label', {}, '任务'), h('div', {class: 'tags'}, tasks.map(task => h('span', {class: 'tag'}, task)))),
      paramDiffNote ? h('div', {class: 'alert warn'}, h('b', {}, '检测到导出参数与当前 export.yaml 预设不一致'),
        h('p', {class: 'small', style: {margin: '4px 0 0'}}, `${paramDiffNote}。已建议勾选 --full 全量重编码以对齐最新预设（如保留历史参数可取消勾选）。`)) : null,
      h('label', {class: 'check-line'}, full, h('span', {}, '全量重编码 --full'), h('small', {class: 'muted'}, '跳过历史 MP4 复用（导出参数变化时使用）')),
      command.node, error,
    ],
    [h('button', {type: 'button', class: 'btn ghost', onclick: () => ctx.closeModal()}, '取消'), submit]));
}
