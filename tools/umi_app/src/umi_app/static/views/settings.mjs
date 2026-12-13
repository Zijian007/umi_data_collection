import { api, h, fill } from '../api.mjs';

function table(rows) {
  return h('table', { class: 'grid compact kv' }, h('tbody', {}, rows.map(([key, value, origin]) => h('tr', {},
    h('th', {}, key), h('td', {}, h('code', {}, value === null || value === undefined ? 'null' : String(value))),
    h('td', { class: 'muted small', title: origin || '' }, origin ? String(origin).split('/').pop() : '')))));
}

export function renderSettings(root) {
  const body = h('div', { class: 'settings' }, h('div', { class: 'empty' }, '正在读取配置…'));
  fill(root, h('div', { class: 'page-head' }, h('div', {}, h('span', { class: 'eyebrow' }, 'SETTINGS'), h('h1', {}, '生效配置（只读）'),
    h('p', { class: 'sub' }, '修改请直接编辑对应 YAML 后刷新；工作台不在线改写算法与导出参数。'))), body);
  api('/api/workbench/settings').then(report => {
    const sections = [
      h('section', { class: 'card' }, h('h3', {}, '数据目录与缓存'), table([
        ['data_root', report.roots.data], ['raw/', report.roots.raw], ['tasks/', report.roots.tasks],
        ['datasets/', report.roots.datasets], ['作业数据库与日志', report.cache_dir], ['项目根目录', report.repo_root]])),
      h('section', { class: 'card' }, h('h3', {}, 'organize.yaml（归档默认值）'), table([
        ['文件', report.organize.config_path], ['task.id', report.organize.task_id], ['task.arm', report.organize.arm],
        ['task.instruction', report.organize.instruction], ['run.mode', report.organize.mode]])),
      h('section', { class: 'card' }, h('h3', {}, '手别 → 硬件套件（hardware/kits/）'), table(
        report.arm_options.map(option => [option.label, option.kits.join('、') || '（无）', option.value]))),
      ...Object.entries(report.operations).map(([kind, settings]) => h('section', { class: 'card' },
        h('h3', {}, `config/operations/${kind}.yaml`),
        table(Object.entries(settings.values).map(([key, value]) => [key, value, settings.origins[key]])))),
    ];
    fill(body, ...sections);
  }).catch(error => fill(body, h('div', { class: 'empty error' }, `读取失败：${error.message}`)));
  return null;
}
