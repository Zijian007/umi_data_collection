# 导出模块阅读指南

入口为 [`umi/apps/export.py`](../apps/export.py) → [`umi/export/dataset.py`](dataset.py) → [`umi/export/episode.py`](episode.py)。`umi.export` 与 `umi.viewer` 处于同一架构层（只读 `umi.store`、`umi.infra`、`umi.core`），禁止反向依赖 `umi.scene`、`umi.reconstruction`、`umi.calibration` 或 `umi.viewer`（由 [`.importlinter`](../../.importlinter) 强制检查）。

## 核心流程与对齐约定

1. **发现与校验（`episode.discover_results()`）**：接受批次、`take` 或 `results` 目录列表，批次内部按 take 名称排序；仅采集状态有效且经 `validate_result()` 校验完整资产哈希的双手任务，未发布或单手 take 收集到 `skipped` 并在摘要输出。
2. **共同时间重采样（`episode.load_episode()`）**：按 `--fps`（默认 30）在双手共同有效时间区间内构建统一时间戳网格，使用 `umi.core.geometry.resample_pose_series()` 线性平移 + SLERP 旋转插值得到左/右 TCP 位姿（统一组装为 14 维 `observation.state`，左手 `xyz + qx qy qz qw` 在前、右手在后），并按最近源视频帧映射提取双手工作镜头画面。
3. **数据集写入与自检（`dataset.export_dataset()`）**：在同父目录临时目录下写入标准 LeRobot 数据集（默认 `v2.1`，支持 `--lerobot-version v3.0`）并写出 `meta/umi_export.json`（记录各 episode 原始 `frame_id`、共同区间与原片帧映射）；写入后通过 LeRobot API 重新打开校验版本、episode 数、总帧数与首末状态一致后再原子重命名发布。

用户参数见[命令行参数](../../docs/命令行参数.md#umi-export)，数据契约测试位于 [`tests/test_export.py`](../../tests/test_export.py)。
