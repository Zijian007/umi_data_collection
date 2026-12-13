import {h, fill, post, badge, fmtTime, fmtDuration, jobBadge, displayCommand, commandBox, JOB_KIND, JOB_STATUS} from '../api.mjs';
import {ctx} from '../app.mjs';
import {dialogShell} from './actions.mjs';
import {openOrganize} from './organize.mjs';

const LANE_LABEL = {heavy: '求解车道', light: '归档/导出车道'};
const LIST_FILTERS = [['all', '全部'], ['active', '运行/排队'], ['failed', '失败/部分']];

export function renderJobs(root, selectedId) {
  const listState = {filter: 'all', query: ''};
  const listSearch = h('input', {type: 'search', class: 'search compact-search', placeholder: '筛选任务或作业…',
    oninput: () => { listState.query = listSearch.value.trim().toLowerCase(); drawList(); }});
  const listChips = h('div', {class: 'chips compact-chips'});
  const listItems = h('div', {class: 'job-list'});
  const listCol = h('div', {class: 'job-list-col'}, h('div', {class: 'job-list-tools'}, listSearch, listChips), listItems);
  const detail = h('div', {class: 'job-detail'});
  let stream = null;
  let reconnectTimer = null;
  let currentId = selectedId;
  fill(root,
    h('div', {class: 'page-head'}, h('div', {}, h('span', {class: 'eyebrow'}, 'JOBS'), h('h1', {}, '作业队列'),
      h('p', {class: 'sub'}, '求解车道严格串行；归档/导出车道独立串行。关闭网页不影响运行，日志保存在缓存目录。'))),
    h('div', {class: 'jobs-layout'}, listCol, detail));

  function confirmCancel(job) {
    const confirmBtn = h('button', {type: 'submit', class: 'btn danger', onclick: async () => {
      confirmBtn.disabled = true;
      ctx.closeModal();
      try {
        await post(`/api/workbench/jobs/${job.id}/cancel`);
        ctx.refreshJobs();
      } catch (error) {
        ctx.toast(error.message, 'bad');
      }
    }}, '确认取消');
    ctx.openModal(dialogShell(
      `取消作业 #${job.id}`,
      job.status === 'running'
        ? '运行中的子进程组将依次收到中断信号，已完成的 take 结果会保留；下游串联步骤将同步取消。'
        : '将从排队队列中移除该作业及其下游串联步骤。',
      h('p', {class: 'muted'}, `目标：${job.title}`),
      [h('button', {type: 'button', class: 'btn ghost', onclick: () => ctx.closeModal()}, '继续运行'), confirmBtn],
    ));
  }

  function pipelineStepper(job, pipeline = null) {
    const source = Array.isArray(pipeline) && pipeline.length ? pipeline : ctx.jobs.filter(item => item.pipeline_id === job.pipeline_id);
    const chain = [...source].sort((a, b) => a.step_index - b.step_index);
    if (chain.length <= 1) return null;
    return h('div', {class: 'pipeline'}, chain.flatMap((step, index) => {
      const [statusLabel, tone] = (step.cancel_requested && step.status === 'running')
        ? ['取消中', 'warn']
        : (JOB_STATUS[step.status] || [step.status, 'muted']);
      return [
        index > 0 ? h('span', {class: 'pipe-arrow'}, '→') : null,
        h('a', {
          class: `pipe-step ${step.id === job.id ? 'current' : ''} ${tone}`,
          href: `#/jobs/${step.id}`,
        }, h('b', {}, `${index + 1}. ${JOB_KIND[step.kind]}`), h('small', {}, ` #${step.id} · ${statusLabel}`)),
      ];
    }));
  }

  function matchesListFilter(job, key) {
    if (key === 'active') return job.status === 'running' || job.status === 'queued';
    if (key === 'failed') return job.status === 'failed' || job.status === 'partial';
    return true;
  }

  function drawList() {
    const allJobs = ctx.jobs;
    fill(listChips, ...LIST_FILTERS.map(([key, label]) => h('button', {
      type: 'button',
      class: `chip ${listState.filter === key ? 'active' : ''}`,
      onclick: () => { listState.filter = key; drawList(); },
    }, label, h('span', {}, allJobs.filter(job => matchesListFilter(job, key)).length))));
    if (!allJobs.length) {
      fill(listItems, h('div', {class: 'empty'}, '还没有作业。在任务页发起归档、求解或导出。'));
      return;
    }
    const jobs = allJobs.filter(job => matchesListFilter(job, listState.filter)
      && (!listState.query || `#${job.id} ${job.title} ${(job.tasks || []).join(' ')}`.toLowerCase().includes(listState.query)));
    if (!jobs.length) {
      fill(listItems, h('div', {class: 'empty small'}, '没有匹配的作业。'));
      return;
    }
    fill(listItems, ...jobs.map(job => {
      const percent = job.progress_total ? Math.round((100 * job.progress_done) / job.progress_total) : null;
      return h('a', {class: `job-item ${job.id === currentId ? 'active' : ''} ${job.status}`, href: `#/jobs/${job.id}`},
        h('div', {class: 'job-line'}, h('b', {}, `#${job.id}`), h('span', {class: 'job-title'}, job.title), jobBadge(job)),
        h('div', {class: 'job-meta'}, badge(JOB_KIND[job.kind], 'muted'), h('span', {}, LANE_LABEL[job.lane]),
          job.depends_on ? h('span', {}, `依赖 #${job.depends_on}`) : null,
          h('span', {}, fmtTime(job.created_at)), job.started_at ? h('span', {}, fmtDuration(job.started_at, job.finished_at)) : null),
        job.status === 'running' ? h('div', {class: 'progress thin'}, h('i', {style: {width: `${percent ?? 6}%`}, class: percent === null ? 'indeterminate' : ''})) : null);
    }));
  }

  function closeStream() {
    clearTimeout(reconnectTimer);
    stream?.close();
    stream = null;
  }

  function showDetail(id) {
    closeStream();
    currentId = id;
    if (!id) {
      fill(detail, h('div', {class: 'empty'}, '选择左侧作业查看实时日志。'));
      return;
    }
    const head = h('div', {class: 'job-head'});
    const terminal = h('pre', {class: 'terminal'});
    const follow = h('input', {type: 'checkbox', checked: true});
    const streamNote = h('span', {class: 'small warn-text', hidden: true});
    const logFilter = h('input', {type: 'search', class: 'search compact-search', placeholder: '过滤日志行（如 ERROR / take_）…',
      oninput: () => renderTerminal()});
    fill(detail, head,
      h('div', {class: 'terminal-bar'},
        h('div', {class: 'terminal-left'}, h('span', {class: 'eyebrow'}, '实时日志'), streamNote),
        h('div', {class: 'terminal-right'}, logFilter, h('label', {class: 'check-line'}, follow, h('span', {}, '自动滚动')))),
      terminal);

    let hasLog = false;
    let rawLog = '';
    function renderTerminal({incremental = ''} = {}) {
      const atBottom = terminal.scrollHeight - terminal.scrollTop - terminal.clientHeight < 40;
      const needle = logFilter.value.trim().toLowerCase();
      if (!needle) {
        if (incremental) terminal.append(document.createTextNode(incremental));
        else terminal.textContent = rawLog;
      } else {
        const lines = rawLog.split('\n').filter(line => line.toLowerCase().includes(needle));
        terminal.textContent = lines.length ? `${lines.join('\n')}\n` : `（没有包含 “${logFilter.value.trim()}” 的日志行）\n`;
      }
      if (follow.checked || atBottom) terminal.scrollTop = terminal.scrollHeight;
    }

    function drawHead(job, pipeline = null) {
      const command = displayCommand(job.command, ctx.repoRoot);
      const percent = job.progress_total ? Math.round((100 * job.progress_done) / job.progress_total) : null;
      if (!hasLog && job.status === 'queued') {
        terminal.textContent = job.depends_on
          ? `正在排队：等待前置作业 #${job.depends_on} 完成后自动开始…\n`
          : `正在排队：等待「${LANE_LABEL[job.lane]}」空闲后自动开始…\n`;
      }
      fill(head,
        h('div', {class: 'job-title-line'}, h('h2', {}, `#${job.id} ${job.title}`), jobBadge(job)),
        pipelineStepper(job, pipeline),
        h('div', {class: 'job-facts'},
          h('span', {}, `${JOB_KIND[job.kind]} · ${LANE_LABEL[job.lane]}`),
          h('span', {}, `创建 ${fmtTime(job.created_at)}`),
          job.started_at ? h('span', {}, `耗时 ${fmtDuration(job.started_at, job.finished_at)}`) : null,
          job.exit_code !== null ? h('span', {}, `退出码 ${job.exit_code}`) : null,
          job.depends_on ? h('a', {href: `#/jobs/${job.depends_on}`}, `依赖 #${job.depends_on}`) : null,
          job.retry_of ? h('a', {href: `#/jobs/${job.retry_of}`}, `重试自 #${job.retry_of}`) : null,
          ...job.tasks.map(task => h('a', {href: `#/task/${encodeURIComponent(task)}`}, task))),
        job.status === 'running' ? h('div', {class: 'progress-block'},
          h('div', {class: 'progress'}, h('i', {style: {width: `${percent ?? 6}%`}, class: percent === null ? 'indeterminate' : ''})),
          h('small', {class: 'muted'}, job.progress_text || '运行中…')) : null,
        job.error ? h('p', {class: ['failed'].includes(job.status) ? 'error-text' : 'muted'}, job.error) : null,
        commandBox(command, {label: '命令', onCopy: ok => ctx.toast(ok ? '已复制命令' : '复制失败', ok ? 'ok' : 'bad')}).node,
        h('div', {class: 'actions-line'},
          ['queued', 'running'].includes(job.status) ? h('button', {class: 'btn small danger', disabled: job.cancel_requested,
            onclick: () => confirmCancel(job)}, job.cancel_requested ? '正在取消…' : '取消') : null,
          ['failed', 'cancelled', 'partial'].includes(job.status)
            ? (job.kind === 'organize'
              ? h('button', {class: 'btn small', onclick: () => openOrganize(job.tasks?.[0] || '')}, '重新归档预览')
              : h('button', {class: 'btn small', onclick: async () => {
                try {
                  const {jobs} = await post(`/api/workbench/jobs/${job.id}/retry`);
                  ctx.toast(`已重新排队 #${jobs.map(item => item.id).join(' → #')}`);
                  await ctx.refreshJobs();
                  ctx.navigate(`#/jobs/${jobs[0].id}`);
                } catch (error) { ctx.toast(error.message, 'bad'); }
              }}, job.status === 'partial' ? '再次运行' : '重试'))
            : null));
    }

    const MAX_TERMINAL_CHARS = 2_000_000;
    function appendLog(text) {
      if (!hasLog) {
        rawLog = '';
        terminal.textContent = '';
        hasLog = true;
      }
      rawLog += text;
      if (rawLog.length > MAX_TERMINAL_CHARS) {  // 长时间运行的作业只保留最近输出，避免页面卡顿
        rawLog = `……（已省略较早的输出）\n${rawLog.slice(-MAX_TERMINAL_CHARS / 2)}`;
        renderTerminal();
      } else {
        renderTerminal({incremental: text});
      }
    }

    let offset = 0;
    let finished = false;
    function connect() {
      stream = new EventSource(`/api/workbench/jobs/${id}/stream?offset=${offset}`);
      stream.addEventListener('log', event => {
        streamNote.hidden = true;
        const payload = JSON.parse(event.data);
        offset = payload.offset;
        appendLog(payload.text);
      });
      stream.addEventListener('status', event => {
        streamNote.hidden = true;
        const payload = JSON.parse(event.data);
        drawHead(payload.job, payload.pipeline);
      });
      stream.addEventListener('done', event => {
        finished = true;
        streamNote.hidden = true;
        const payload = JSON.parse(event.data);
        drawHead(payload.job, payload.pipeline);
        closeStream();
        ctx.refreshJobs();
      });
      stream.onerror = async () => {  // 断线（如服务重启）后从已收到的位置续传；永久错误则停止重连
        closeStream();
        if (finished || currentId !== id) return;
        streamNote.hidden = false;
        streamNote.textContent = '日志连接中断，正在重连…';
        try {
          const probe = await fetch(`/api/workbench/jobs/${id}`, {cache: 'no-store'});
          if (probe.status === 404 || probe.status === 403) {
            finished = true;
            streamNote.textContent = probe.status === 404 ? '该作业不存在或已被清理，已停止重连' : '访问被拒绝，已停止重连';
            return;
          }
        } catch { /* 网络或服务暂不可用，继续定时重连 */ }
        if (!finished && currentId === id) reconnectTimer = setTimeout(connect, 3000);
      };
    }
    connect();
  }

  drawList();
  showDetail(selectedId || ctx.jobs[0]?.id || null);
  const unsubscribe = ctx.onJobsUpdated(drawList);
  return () => { unsubscribe(); currentId = null; closeStream(); };
}
