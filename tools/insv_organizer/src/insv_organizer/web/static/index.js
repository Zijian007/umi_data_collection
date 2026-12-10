// INSV Organizer 前端：收件箱 → 批次时间线 → 提交。
// 所有标注改动都经服务端一次性生效、自动编排并可撤销；页面只负责展示和发起改动。

const state = {
  config: {},
  data: { batches: [], inbox: [], ignored: [], plan: { errors: [], entries: [] }, undo: null, job: null },
  view: { kind: "inbox" },          // { kind: "inbox" } | { kind: "ignored" } | { kind: "batch", scene, batch }
  selected: new Set(),              // 收件箱中勾选的视频
  detailId: null,                   // 详情面板中的视频
  receipt: null,
};

const byId = (id) => document.getElementById(id);
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[char]));

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

// ---------- 格式化 ----------

function clock(capturedAt) {
  return capturedAt ? capturedAt.slice(11, 19) : "--:--:--";
}

function duration(seconds) {
  if (!seconds) return "时长未知";
  const total = Math.round(seconds);
  return total >= 60 ? `${Math.floor(total / 60)}m${String(total % 60).padStart(2, "0")}s` : `${total}s`;
}

function size(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let index = 0;
  while (value >= 1024 && index < units.length - 1) { value /= 1024; index += 1; }
  return `${value.toFixed(index ? 1 : 0)} ${units[index]}`;
}

const ROLE_LABELS = { mapping: "建图", work: "操作任务", ignore: "忽略" };

// ---------- 提示与撤销 ----------

let toastTimer = null;

function toast(text, kind = "") {
  const node = byId("toast");
  byId("toast-text").textContent = text;
  node.className = `toast ${kind}`;
  node.hidden = false;
  const undoButton = byId("undo-button");
  undoButton.hidden = !state.data.undo;
  undoButton.textContent = state.data.undo ? `撤销「${state.data.undo}」` : "撤销";
  clearTimeout(toastTimer);
  if (kind !== "bad") toastTimer = setTimeout(() => { node.hidden = true; }, 8000);
}

async function undo() {
  if (!state.data.undo) return;
  try {
    const { undone } = await api("/api/undo", { method: "POST" });
    await refresh();
    toast(`已撤销：${undone}`, "ok");
  } catch (error) {
    toast(error.message, "bad");
  }
}

// 一次标注改动：服务端快照、改动、自动编排；之后刷新并给出撤销入口。
async function change(items, label) {
  try {
    await api("/api/recordings/bulk", { method: "PATCH", body: JSON.stringify({ items, label }) });
    await refresh();
    toast(label, "ok");
  } catch (error) {
    toast(error.message, "bad");
  }
}

// ---------- 后台任务（扫描 / 提交） ----------

async function followJob(job) {
  const panel = byId("job");
  while (job && job.state === "running") {
    panel.hidden = false;
    byId("job-text").textContent = `${job.label}：${job.message}${job.total ? `（${job.done}/${job.total}）` : ""}`;
    byId("job-progress").value = job.total ? job.done / job.total : 0;
    await new Promise((resolve) => setTimeout(resolve, 500));
    job = (await api("/api/job")).job;
  }
  panel.hidden = true;
  if (!job) throw new Error("后台任务状态丢失，请刷新页面");
  if (job.state === "failed") throw new Error(`${job.label}失败：${job.error}`);
  return job;
}

async function runJob(path, button, payload) {
  button.disabled = true;
  try {
    const { job } = await api(path, { method: "POST", body: JSON.stringify(payload) });
    return await followJob(job);
  } finally {
    button.disabled = false;
  }
}

async function scan() {
  try {
    const job = await runJob("/api/scan", byId("scan-button"));
    await refresh();
    await showDraft();
    const failed = job.result.errors?.length ? `，${job.result.errors.length} 个文件读取失败` : "";
    const badFormat = job.result.invalid_format?.length ? `，跳过 ${job.result.invalid_format.length} 段格式不符原片` : "";
    const archived = job.result.archived ? `，跳过 ${job.result.archived} 段已归档原片` : "";
    toast(`扫描完成：发现 ${job.result.discovered} 个文件${archived}${badFormat}${failed}`, (failed || badFormat) ? "warn" : "ok");
  } catch (error) {
    toast(error.message, "bad");
  }
}

// ---------- 数据 ----------

async function refresh() {
  state.data = await api("/api/timeline");
  if (state.data.job?.kind === "commit" && state.data.job.state === "done") state.receipt = state.data.job.result;
  const inboxIds = new Set(state.data.inbox.map((item) => item.id));
  state.selected.forEach((id) => { if (!inboxIds.has(id)) state.selected.delete(id); });
  if (state.detailId !== null && !findRecording(state.detailId)) state.detailId = null;
  if (state.view.kind === "batch" && !findBatch(state.view.scene, state.view.batch)) state.view = { kind: "inbox" };
  render();
}

function eventMembers(event) {
  return [event.left, event.right, ...event.extra].filter(Boolean);
}

function allRecordings() {
  return [
    ...state.data.inbox,
    ...state.data.ignored,
    ...state.data.batches.flatMap((batch) => batch.events.flatMap(eventMembers)),
  ];
}

function findRecording(id) {
  return allRecordings().find((recording) => recording.id === id) || null;
}

// id 每次启动都会重新编号；media_key 随原片内容变化，保证浏览器缓存不会串到别的视频。
function media(kind, recording) {
  return `/media/${kind}/${recording.id}?v=${encodeURIComponent(recording.media_key)}`;
}

function findBatch(scene, batch) {
  return state.data.batches.find((item) => item.scene_id === scene && item.batch_id === batch) || null;
}

function batchOf(id) {
  return state.data.batches.find((batch) => batch.events.some((event) => eventMembers(event).some((member) => member.id === id)));
}

// ---------- 待提交批次 ----------

function openBatch(scene, batch) {
  state.view = { kind: "batch", scene, batch };
  state.detailId = null;
  render();
}

async function stage() {
  const result = await api("/api/stage", { method: "POST" });
  await refresh();
  openBatch(result.scene_id, result.batch_id);
}

async function showDraft() {
  const draft = state.data.batches.find((batch) => batch.pending);
  if (draft) {
    if (state.view.kind !== "batch" || !findBatch(state.view.scene, state.view.batch)?.pending) {
      openBatch(draft.scene_id, draft.batch_id);
    }
  } else if (state.data.inbox.some((recording) => recording.captured_at && recording.status !== "missing")) {
    await stage();
  }
}

// ---------- 渲染 ----------

function render() {
  renderSidebar();
  renderMain();
  byId("undo-button").hidden = !state.data.undo;
}

function renderSidebar() {
  byId("inbox-count").textContent = state.data.inbox.length;
  byId("ignored-count").textContent = state.data.ignored.length;
  byId("batch-links").innerHTML = state.data.batches.map((batch) => {
    const active = state.view.kind === "batch" && state.view.scene === batch.scene_id && state.view.batch === batch.batch_id;
    const badge = batch.issues ? `<span class="count bad">${batch.issues} 待处理</span>`
      : batch.pending ? `<span class="count">${batch.pending} 待提交</span>` : '<span class="count ok">已提交</span>';
    return `<button class="view-link ${active ? "active" : ""}" type="button"
        data-scene="${esc(batch.scene_id)}" data-batch="${esc(batch.batch_id)}">
        <span>${esc(batch.scene_id)} / ${esc(batch.batch_id)}</span>${badge}</button>`;
  }).join("");
  document.querySelectorAll(".view-link[data-view]").forEach((link) => {
    link.classList.toggle("active", state.view.kind === link.dataset.view);
  });
}

function renderMain() {
  const main = byId("main");
  let content;
  if (state.view.kind === "batch") content = batchView(findBatch(state.view.scene, state.view.batch));
  else if (state.view.kind === "ignored") content = ignoredView();
  else content = inboxView();
  const detail = state.detailId !== null ? findRecording(state.detailId) : null;
  main.innerHTML = `<div class="content">${receiptView()}${content}</div>${detail ? detailPanel(detail) : ""}`;
  main.classList.toggle("with-detail", Boolean(detail));
  lazyPosters();
}

function issueList(issues) {
  return issues.length ? `<ul class="issues">${issues.map((issue) => `<li>${esc(issue)}</li>`).join("")}</ul>` : "";
}

// 收件箱：还没有进入任何批次的原片。

function inboxSkipSummary() {
  const parts = [];
  const archived = state.data.archived_count || 0;
  const duplicates = state.data.duplicate_count || 0;
  const otherKit = state.data.skipped_other_kit || {};
  const otherEntries = Object.entries(otherKit);
  if (archived) parts.push(`已跳过 ${archived} 段已归档原片`);
  if (duplicates) parts.push(`已跳过 ${duplicates} 段重复副本`);
  if (otherEntries.length) {
    const total = otherEntries.reduce((sum, [, n]) => sum + n, 0);
    const detail = otherEntries.map(([serial, n]) => `${serial}: ${n}`).join("、");
    parts.push(`已跳过 ${total} 段非当前 kit 原片（${detail}）`);
  }
  return parts.join("；");
}

function invalidFormatBanner() {
  const bad = state.data.invalid_format || [];
  if (!bad.length) return "";
  const lines = bad.map((item) => `<li><strong>${esc(item.name)}</strong>：${esc(item.reason)}</li>`).join("");
  return `<div class="notice bad"><strong>⚠ 已自动跳过 ${bad.length} 个不符合 X3 360 4K60（3840×1920 @ 59.94 fps）的原片（原文件未删除）：</strong><ul>${lines}</ul></div>`;
}

function inboxView() {
  const items = state.data.inbox;
  const selectedCount = state.selected.size;
  const skipNote = inboxSkipSummary();
  const formatWarn = invalidFormatBanner();
  if (!items.length) {
    return `<div class="view-header"><h2>收件箱</h2></div>
      ${formatWarn}
      <div class="empty">${skipNote ? `${esc(skipNote)}。` : ""}
        新放入 inbox 的原片点“重新扫描”后会出现在这里。</div>`;
  }
  return `
    <div class="view-header">
      <div><h2>收件箱 <span class="muted">${items.length} 段</span></h2>
        ${skipNote ? `<p class="muted">${esc(skipNote)}</p>` : ""}
        </div>
    </div>
    ${formatWarn}
    <div class="actions">
      <button type="button" data-action="stage">按建议编排收件箱</button>
      <button type="button" data-action="as-mapping" ${selectedCount ? "" : "disabled"}>所选设为建图</button>
      <button type="button" data-action="as-work" ${selectedCount ? "" : "disabled"}>所选设为任务</button>
      <button type="button" data-action="ignore" ${selectedCount ? "" : "disabled"}>忽略所选</button>
      <span class="spacer"></span>
      <button type="button" data-action="select-all">${selectedCount === items.length ? "取消全选" : "全选"}</button>
    </div>
    <div class="grid">${items.map(inboxCard).join("")}</div>`;
}

function suggestion(recording) {
  return recording.suggestion_role === "mapping" ? "mapping" : "work";
}

function inboxCard(recording) {
  const checked = state.selected.has(recording.id);
  const missing = recording.status === "missing";
  // 收件箱里的视频本来就还没有用途、场景和批次，只显示其余问题（如缺录制时间）。
  const issues = recording.issues.filter((issue) => !/必须选择视频用途|必须填写场景|录像尚未编入批次/.test(issue));
  const thumbnail = missing ? '<span class="missing">源文件不在 inbox</span>'
    : state.config.preview?.enabled === false ? ""
    : `<img alt="" data-poster="${media("thumbnail", recording)}" onerror="this.remove()">`;
  return `
    <article class="card ${checked ? "checked" : ""} ${state.detailId === recording.id ? "focused" : ""}" data-open="${recording.id}">
      <label class="check" title="选择"><input type="checkbox" data-select="${recording.id}" ${checked ? "checked" : ""}></label>
      ${thumbnail ? `<div class="thumb">${thumbnail}</div>` : ""}
      <div class="card-body">
        <div class="name" title="${esc(recording.name)}">${esc(recording.name)}</div>
        <div class="meta">${clock(recording.captured_at)} · ${duration(recording.duration_seconds)} · ${esc(recording.arm || "侧别未知")}</div>
        <span class="chip ${suggestion(recording)}">建议：${ROLE_LABELS[suggestion(recording)]}</span>
        <div class="quick">
          <button type="button" data-add="mapping" data-id="${recording.id}" ${missing ? "disabled" : ""}>加入为建图</button>
          <button type="button" data-add="work" data-id="${recording.id}" ${missing ? "disabled" : ""}>加入为任务</button>
        </div>
        ${issueList(issues)}
      </div>
    </article>`;
}

async function inboxAction(action) {
  const ids = [...state.selected];
  let items;
  let label;
  if (action === "as-mapping" || action === "as-work") {
    const role = action === "as-mapping" ? "mapping" : "work";
    items = ids.map((id) => ({ id, updates: { role } }));
    label = `${ids.length} 段设为${ROLE_LABELS[role]}`;
  } else {
    items = ids.map((id) => ({ id, updates: { role: "ignore" } }));
    label = `忽略 ${ids.length} 段`;
  }
  state.selected.clear();
  await change(items, label);
  if (!state.data.inbox.length && action !== "ignore") await showDraft();
}

// 批次时间线：左右两条泳道，建图与 take 按录制时间排列。

// 同一批次里录制间隔超过这个时长，通常是另一轮采集，提醒用户考虑拆分批次。
const LONG_GAP_HOURS = 3;

function batchSpanWarning(events) {
  const times = events.map((event) => event.captured_at).filter(Boolean).map((value) => new Date(value).getTime());
  if (times.length < 2) return "";
  const days = new Set(events.map((event) => event.captured_at?.slice(0, 10)).filter(Boolean)).size;
  const longestGap = Math.max(...times.slice(1).map((time, index) => time - times[index])) / 3600000;
  if (days < 2 && longestGap < LONG_GAP_HOURS) return "";
  const span = days > 1 ? `跨越 ${days} 天` : "中间有长时间停顿";
  return `<div class="notice">本批次的录制${span}（最长间隔 ${longestGap.toFixed(1)} 小时）。如果这是不同轮次的采集，建议拆成不同批次：
    在详情里把暂不提交的视频移回收件箱，提交当前批次后再整理。</div>`;
}

function eventRows(events) {
  let day = null;
  return events.map((event) => {
    const eventDay = event.captured_at?.slice(0, 10) || "录制时间未知";
    const separator = eventDay !== day ? `<div class="date-row">${esc(eventDay)}</div>` : "";
    day = eventDay;
    return separator + eventRow(event);
  }).join("");
}

function batchView(batch) {
  if (!batch) return '<div class="empty">批次不存在。</div>';
  const maps = batch.events.filter((event) => event.kind === "map").length;
  const takes = batch.events.filter((event) => event.kind === "take").length;
  const key = `${batch.scene_id}/${batch.batch_id}`;
  const destination = state.data.plan.batches[key] || {};
  return `
    <div class="view-header">
      <div><h2>${esc(batch.scene_id)} / ${esc(batch.batch_id)}</h2>
        <p class="muted">${maps} 轮建图 · ${takes} 个 take · ${batch.pending} 段待提交${batch.issues ? ` · <span class="bad">${batch.issues} 段有问题</span>` : ""}</p></div>
      ${batch.pending ? '<button type="button" data-action="reorganize">重新按时间编排</button>' : ""}
    </div>
    ${batch.pending ? reviewView(batch, destination) : ""}
    ${batchSpanWarning(batch.events)}
    <div class="timeline">
      <div class="lane-head"><span>时间</span><span>左手</span><span>右手</span></div>
      ${eventRows(batch.events)}
    </div>`;
}

function eventRow(event) {
  const issues = [...new Set(eventMembers(event).flatMap((member) => member.issues))];
  const title = event.kind === "map" ? `建图 ${esc(event.label || "（待编号）")}` : esc(event.label || "（待编号）");
  // 共享建图横跨两列；侧别未知的单段视频同样横跨两列，并标明需要确认侧别。
  const unknownArm = !event.shared && !event.left && !event.right && event.extra.length === 1;
  const lanes = event.shared || unknownArm
    ? `<div class="lane shared">${laneCell(event.left || event.right || event.extra[0])}${unknownArm ? ' <span class="warn small">侧别未知</span>' : ""}</div>`
    : `<div class="lane">${laneCell(event.left)}</div><div class="lane">${laneCell(event.right)}</div>`;
  const extra = event.extra.length && !event.shared && !unknownArm
    ? `<div class="extra">同一编号还有（侧别重复或未知）：${event.extra.map(cellButton).join("")}</div>` : "";
  return `
    <div class="event ${event.kind} ${event.committed ? "committed" : ""} ${issues.length ? "has-issues" : ""}">
      <div class="when">${clock(event.captured_at)}<div class="event-title">${title}</div></div>
      ${lanes}
      ${extra}
      ${issues.length ? `<div class="event-issues">${issueList(issues)}</div>` : ""}
    </div>`;
}

function laneCell(recording) {
  return recording ? cellButton(recording) : '<span class="empty-lane">—</span>';
}

function cellButton(recording) {
  const mark = recording.status === "committed" ? '<span class="mark ok" title="已提交">✓</span>'
    : recording.issues.length ? '<span class="mark bad" title="有问题">!</span>' : "";
  return `<button type="button" class="cell ${state.detailId === recording.id ? "focused" : ""}" data-open="${recording.id}">
      ${mark}<span>${duration(recording.duration_seconds)}</span><small>${esc(recording.name)}</small></button>`;
}

function ignoredView() {
  const items = state.data.ignored;
  return `
    <div class="view-header"><div><h2>已忽略 <span class="muted">${items.length} 段</span></h2>
      <p class="muted">这些视频不会导入；恢复后回到收件箱。</p></div></div>
    ${items.length ? `<div class="list">${items.map((recording) => `
      <div class="row">
        <span>${clock(recording.captured_at)}</span><span class="name">${esc(recording.name)}</span>
        <span class="muted">${duration(recording.duration_seconds)}</span>
        <button type="button" data-restore="${recording.id}">恢复</button>
      </div>`).join("")}</div>` : '<div class="empty">没有忽略的视频。</div>'}`;
}

// 详情面板：预览与单段视频的字段。

function detailPanel(recording) {
  const kitArm = state.config.kit?.serial_to_arm?.[recording.camera_serial];
  const batch = batchOf(recording.id);
  const committed = recording.status === "committed";
  const disabled = committed ? "disabled" : "";
  const field = (label, control) => `<label class="field"><span>${label}</span>${control}</label>`;
  const roleSelect = `<select data-field="role" ${disabled}>
      <option value="" ${recording.role ? "" : "selected"}>未分类（收件箱）</option>
      ${["mapping", "work", "ignore"].map((role) => `<option value="${role}" ${recording.role === role ? "selected" : ""}>${ROLE_LABELS[role]}</option>`).join("")}
    </select>`;
  const armControl = kitArm
    ? `<div class="readonly">${esc(kitArm)}（kit.yaml）</div>`
    : (state.config.kit?.enabled && recording.camera_serial)
      ? `<div class="readonly">未在当前 kit.yaml 绑定${recording.arm ? `（原：${esc(recording.arm)}）` : ""}</div>`
      : `<select data-field="arm" ${disabled}><option value="">未选择</option>${["left", "right"].map((arm) =>
          `<option value="${arm}" ${recording.arm === arm ? "selected" : ""}>${arm}</option>`).join("")}</select>`;
  return `
    <aside class="detail" aria-label="视频详情">
      <div class="detail-head"><strong title="${esc(recording.name)}">${esc(recording.name)}</strong>
        <button type="button" class="icon" data-action="close-detail" aria-label="关闭">×</button></div>
      ${recording.status === "missing" ? '<div class="missing">源文件不在 inbox，找回后重新扫描</div>'
        : state.config.preview?.enabled === false ? "" : `
      <video controls preload="none" poster="${media("thumbnail", recording)}">
        <source src="${media("quick", recording)}" type="video/mp4"></video>
      <button type="button" class="link" data-full-preview="${recording.id}">播放完整视频</button>`}
      <p class="meta">${esc(recording.captured_at || "录制时间未知")} · ${duration(recording.duration_seconds)} · ${size(recording.size_bytes)}<br>
        ${esc(recording.camera_serial || "未识别序列号")}${committed ? ' · <span class="ok">已提交</span>' : ""}</p>
      ${issueList(recording.issues)}
      <div class="fields">
        ${field("用途", roleSelect)}
        ${field("侧别", armControl)}
        ${recording.role === "mapping" ? field("建图轮次", `<input data-field="mapping_epoch" value="${esc(recording.mapping_epoch || "")}" placeholder="自动编号" ${disabled}>`) : ""}
        ${recording.role === "work" ? field("任务编号", `<input data-field="take_id" value="${esc(recording.take_id || "")}" placeholder="自动编号" ${disabled}>`) : ""}
        ${field("备注", `<textarea data-field="review_note" rows="2" ${disabled}>${esc(recording.review_note || "")}</textarea>`)}
      </div>
      ${batch && !committed ? '<button type="button" data-action="to-inbox">移回收件箱</button>' : ""}
    </aside>`;
}

async function detailChange(element) {
  const recording = findRecording(state.detailId);
  const updates = { [element.dataset.field]: element.value };
  const fieldName = element.closest(".field").querySelector("span").textContent;
  await change([{ id: recording.id, updates }], `${recording.name}：修改${fieldName}`);
}

function lazyPosters() {
  const images = document.querySelectorAll("img[data-poster]");
  const load = (image) => { image.src = image.dataset.poster; image.removeAttribute("data-poster"); };
  if (!("IntersectionObserver" in window)) { images.forEach(load); return; }
  const observer = new IntersectionObserver((entries) => {
    entries.filter((entry) => entry.isIntersecting).forEach((entry) => { load(entry.target); observer.unobserve(entry.target); });
  }, { rootMargin: "300px" });
  images.forEach((image) => observer.observe(image));
}

// ---------- 确认归档与交接 ----------

function batchPayload() {
  return { batch_id: state.view.batch };
}

function reviewView(batch, destination) {
  const { kit, path, instruction, batch_conflict } = destination;
  const busy = state.data.job?.state === "running";
  return `<section class="batch-review">
    <div class="review-heading">
      <div>${path ? `<div class="batch-path" title="${esc(path)}">${esc(path)}</div>` : ""}
        <span class="muted small">${kit ? `Kit ${esc(kit)} · ` : ""}复制并校验原片，保留源文件</span></div>
      <button class="primary" type="button" data-action="commit" ${batch.issues || busy ? "disabled" : ""}>提交当前批次</button>
    </div>
    ${batch.issues ? `<p class="bad small">时间线里有 ${batch.issues} 段视频待处理。</p>` : ""}
    ${instruction ? `<p class="small task-instruction">任务指令 · ${esc(instruction)}</p>` : ""}
    ${batch_conflict ? '<p><button type="button" data-action="renumber">重新生成批次编号</button></p>' : ""}
  </section>`;
}

function receiptView() {
  if (!state.receipt?.batches?.length) return "";
  const current = state.receipt.batches.filter((batch) => state.view.kind !== "batch"
    || (batch.scene === state.view.scene && batch.batch === state.view.batch));
  return current.map((batch) => `<section class="batch-review receipt">
    <strong>已提交 ${esc(batch.scene)}/${esc(batch.batch)} · 新增 ${batch.takes} 个 take · ${batch.recordings} 段原片</strong>
    <p class="batch-path">${esc(batch.path)}</p>
    <div class="muted small">在 ${esc(batch.working_directory)} 运行</div>
    <div class="command"><code>${esc(batch.command)}</code><button type="button" data-copy="${esc(batch.command)}">复制命令</button></div>
  </section>`).join("");
}

async function submitBatch(button) {
  try {
    const job = await runJob("/api/commit", button, batchPayload());
    state.receipt = job.result;
    await refresh();
  } catch (error) {
    await refresh();
    toast(error.message, "bad");
  }
}

// ---------- 事件绑定 ----------

function bind() {
  byId("scan-button").addEventListener("click", scan);
  byId("undo-button").addEventListener("click", undo);
  document.querySelector(".views").addEventListener("click", (event) => {
    const link = event.target.closest(".view-link");
    if (!link) return;
    state.detailId = null;
    if (link.dataset.view) {
      state.view = { kind: link.dataset.view };
    } else {
      openBatch(link.dataset.scene, link.dataset.batch);
      return;
    }
    render();
  });

  const main = byId("main");
  main.addEventListener("click", async (event) => {
    const copy = event.target.closest("[data-copy]");
    if (copy) {
      try {
        await navigator.clipboard.writeText(copy.dataset.copy);
        toast("已复制命令", "ok");
      } catch (_) {
        const selection = window.getSelection();
        const range = document.createRange();
        range.selectNodeContents(copy.previousElementSibling);
        selection.removeAllRanges();
        selection.addRange(range);
        toast("命令已选中，请按 Ctrl+C 或 ⌘C 复制");
      }
      return;
    }
    const select = event.target.closest("[data-select]");
    if (select) {
      const id = Number(select.dataset.select);
      if (select.checked) state.selected.add(id); else state.selected.delete(id);
      renderMain();
      return;
    }
    if (event.target.closest(".check")) return;
    const add = event.target.closest("[data-add]");
    if (add) {
      const recording = findRecording(Number(add.dataset.id));
      await change([{ id: recording.id, updates: { role: add.dataset.add } }],
        `${recording.name} 加入本批次（${ROLE_LABELS[add.dataset.add]}）`);
      if (!state.data.inbox.length) await showDraft();
      return;
    }
    const action = event.target.closest("[data-action]")?.dataset.action;
    if (action === "commit") {
      await submitBatch(event.target.closest("button"));
    } else if (action === "select-all") {
      const all = state.selected.size === state.data.inbox.length;
      state.selected = new Set(all ? [] : state.data.inbox.map((item) => item.id));
      renderMain();
    } else if (["as-mapping", "as-work", "ignore"].includes(action)) {
      await inboxAction(action);
    } else if (action === "stage" || action === "renumber") {
      const button = event.target.closest("button");
      button.disabled = true;
      try {
        if (action === "stage") await stage();
        else {
          const result = await api("/api/batches/renumber", { method: "POST", body: JSON.stringify(batchPayload()) });
          await refresh();
          openBatch(result.scene_id, result.batch_id);
        }
      } catch (error) {
        toast(error.message, "bad");
      } finally {
        if (button.isConnected) button.disabled = false;
      }
    } else if (action === "reorganize") {
      try {
        await api("/api/batches/reorganize", { method: "POST", body: JSON.stringify(batchPayload()) });
        await refresh();
        toast("已按录制时间重新编排本批次", "ok");
      } catch (error) {
        toast(error.message, "bad");
      }
    } else if (action === "close-detail") {
      state.detailId = null;
      renderMain();
    } else if (action === "to-inbox") {
      const recording = findRecording(state.detailId);
      await change([{ id: recording.id, updates: { role: "" } }], `${recording.name} 移回收件箱`);
    } else if (event.target.closest("[data-restore]")) {
      const id = Number(event.target.closest("[data-restore]").dataset.restore);
      await change([{ id, updates: { role: "" } }], `恢复 ${findRecording(id).name}`);
    } else if (event.target.closest("[data-full-preview]")) {
      const video = main.querySelector(".detail video");
      const full = findRecording(Number(event.target.closest("[data-full-preview]").dataset.fullPreview));
      video.innerHTML = `<source src="${media("preview", full)}" type="video/mp4">`;
      video.load();
      video.play().catch(() => {});
    } else if (event.target.closest("[data-open]") && !event.target.closest(".detail")) {
      state.detailId = Number(event.target.closest("[data-open]").dataset.open);
      renderMain();
    }
  });
  main.addEventListener("change", (event) => {
    if (event.target.matches(".detail [data-field]")) detailChange(event.target);
  });
  document.addEventListener("keydown", (event) => {
    const typing = event.target instanceof Element && event.target.closest("input, textarea, select");
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z" && !typing) {
      event.preventDefault();
      undo();
    } else if (event.key === "Escape") {
      if (state.detailId !== null) { state.detailId = null; renderMain(); }
    }
  });
}

async function init() {
  bind();
  try {
    state.config = await api("/api/config");
    byId("scene-name").textContent = state.config.scene.name || state.config.scene.id;
    await refresh();
    if (state.data.job?.state === "running") {
      await followJob(state.data.job);
      await refresh();
    }
    await showDraft();
  } catch (error) {
    byId("main").innerHTML = `<div class="empty bad">页面初始化失败：${esc(error.message)}<br>请检查服务端日志后重新加载。</div>`;
  }
}

init();
