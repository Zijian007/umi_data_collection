# 导出模块阅读指南

入口为 [`umi/apps/export.py`](../apps/export.py) → [`umi/export/dataset.py`](dataset.py) → [`umi/export/episode.py`](episode.py)（位姿参考系变换位于 [`umi/export/frames.py`](frames.py)）。`umi.export` 与 `umi.viewer` 处于同一架构层（只读 `umi.store`、`umi.infra`、`umi.core`），禁止反向依赖 `umi.scene`、`umi.reconstruction`、`umi.calibration` 或 `umi.viewer`（由 [`.importlinter`](../../.importlinter) 强制检查）。

## 核心流程与对齐约定

1. **发现与校验（`episode.discover_results()`）**：接受场景、批次、`take` 或 `results` 目录列表，场景自动展开各批次并按批次和 take 名称排序；收集状态有效且经 `validate_result()` 校验完整资产哈希的单手或双手非局部任务，未发布 take 收集到 `skipped` 并在摘要输出（同一数据集内拒绝混导不同有效手集合，也拒绝 `local` 局部回退结果）。
2. **共同时间重采样、法兰对齐与夹爪归一化（`episode.load_episode()`）**：按 `--fps`（默认 30）在“公共时间区间、轨迹时间范围及各自首尾有效 `tag_distance_mm` 区间”的交集内构建统一时间戳网格（不外推首尾夹爪）；使用 `umi.core.geometry.resample_pose_series()` 线性平移 + SLERP 旋转插值得到有效手 TCP 位姿；默认按 `--pose-target g2_flange` 校验有效手为 `genie_omnipicker_axes_v1` 并按 G2 OmniPicker URDF 固定链右乘 $T_{\text{tcp},F_L}$ / $T_{\text{tcp},F_R}$ 对齐真机末端法兰（`arm_l_end_link` / `arm_r_end_link`，均沿 $-Z$ 回退 `0.14918 m`，且右法兰相对左法兰绕 $+Z$ 转 $180^\circ$；传 `--pose-target tcp` 可保留原始夹爪 TCP）；旋转矩阵取前两列按列拼接得到 `rot6d`；夹爪支持 `--gripper-mode`（默认 `continuous`，保留 `binary` 可选）：`continuous` 模式先对有效 `tag_distance_mm` 观测做 3 帧中值滤波去除单帧毛刺，再按时间线性插值并按 `[closed_mm, open_mm]` 线性归一化截断为连续 `[0.0, 1.0]` 写入 `state.pose`（`0.0` 全开、`1.0` 全闭；端点按 CLI 覆盖 → `episode.json` → `evidence/.../tag_distance.json` → `kit.tag_distance` → 默认 `hardware/grippers/gripper.yaml` 解析），并对有效手的 `action.pose` 夹爪列执行离线二值指令反推（滞回双阈值 `0.4/0.6` 确认事件 → 回溯斜坡起跳帧 → 前移 `0.10 s` 提前量，参数可在 `export.yaml` 调整），对齐 G2 真机动力学；`binary` 模式沿用原有线性插值 + `close_threshold_mm` 二值化（`> close_threshold_mm` 为 `0.0` 开，`<= close_threshold_mm` 为 `1.0` 闭）；组装为 20 维 `state.pose`（左手 `xyz + rot6d_0..5 + gripper` 在前、右手在后；单手任务将缺失一侧填为合法单位位姿 `[0, 0, 0, 1, 0, 0, 0, 1, 0, 0]`）与 20 维 `action.pose`（位姿列错 1 帧、末帧沿用 `state[-1]`），并按最近源视频帧映射提取有效手的工作镜头画面。
3. **数据集写入与自检（`dataset.export_dataset()`）**：LeRobot `v2.1` 默认按多进程（`spawn`）跳过 PNG 中转、直接从 `front.mp4` 按帧映射流式编码为 H.264（`runtime.video_hwaccel` 允许且硬件就绪时优先使用 `h264_nvenc` `bf=0`，否则自动回退 `libx264`；`yuv420p`，`g=2`）并同步计算通道统计量，O(1) 写出单集 Parquet，随后写出 `meta/umi_export.json`（记录 `arms`、`pose_frame='world'`、`pose_target`、`gripper_mode`、`gripper_semantics='close_ratio_0_open_1_closed'`、`gripper_action_inference`、`video_codec='h264'`、`action_shift_frames=1`、各 episode 对齐变换、夹爪参数/截断诊断及来源与原始 `frame_id` / `coordinates`、共同区间与原片帧映射，单手数据集另记录 `inactive_arm_fill='identity_pose'`）；若 `continuous` 模式下某批次某只手超过 95% 帧被截断成单一端值，会在 `stderr` 输出饱和提醒及实测 `p1~p99` 范围；写入后通过 LeRobot API 重新打开校验版本、episode 数、总帧数与首末 `state.pose`/`action.pose` 一致后再原子重命名发布（`v3.0` 走原生 writer）。

## 运行环境依赖

导出进程运行在 [config/operations/export.yaml](../../config/operations/export.yaml) 的 `python`（或 `UMI_EXPORT_PYTHON`）指定的外部环境中，不依赖本仓库 `.deps/` 内的 SLAM / OpenCV 编译链，仅需以下 Python 包：

- `lerobot`（对应目标 `v2.1` 或 `v3.0` 数据集 API）
- `av`（PyAV，视频帧读取与 `video_backend='pyav'`）
- `numpy`、`scipy`（`scipy.spatial.transform.Rotation` / `Slerp`）
- `pyyaml` 或 `ruamel.yaml`（`umi.config.operational_settings` 读取 `export.yaml`；已内置 PyYAML 回退）

用户参数见[命令行参数](../../docs/命令行参数.md#umi-export)，数据契约测试位于 [`tests/export/test_lerobot_export.py`](../../tests/export/test_lerobot_export.py)。
