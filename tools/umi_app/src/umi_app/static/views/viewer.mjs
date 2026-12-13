import {h, fill} from '../api.mjs';

export function renderViewer(root, params) {
  const standalone = new URLSearchParams();
  for (const key of ['task', 'recording']) if (params.get(key)) standalone.set(key, params.get(key));
  const embedded = new URLSearchParams(standalone);
  embedded.set('embed', '1');
  const task = params.get('task');
  fill(root, h('div', {class: 'viewer-shell'},
    h('div', {class: 'viewer-bar'},
      task ? h('a', {class: 'back', href: `#/task/${encodeURIComponent(task)}`}, `← 返回 ${task}`) : h('a', {class: 'back', href: '#/'}, '← 任务总览'),
      h('span', {class: 'muted'}, 'UMI Trace：3D 轨迹 · 同步视频 · 排除 / 恢复（与任务页排除状态互通）'),
      h('a', {class: 'btn small ghost', href: `/viewer/?${standalone}`, target: '_blank', rel: 'noopener'}, '新窗口打开')),
    h('iframe', {class: 'viewer-frame', src: `/viewer/?${embedded}`, title: 'UMI Trace 3D 查看器'})));
  return null;
}
