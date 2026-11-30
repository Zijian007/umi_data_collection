# 逐手独立 ORB + 持续海报后端（`poster_independent`）

在无预建工作区地图时，各自为左/右手运行独立单目 ORB-SLAM3 建图与分段惯性对齐，再将环境镜头海报角点因子联合接入融合图并把双手统一到同一任务海报坐标。入口为 `task.execute_task()`。

## 适用场景与定位

- 与 [poster_vio](../poster_vio/README.md)（原生联合特征 VIO）和 [scene_map](../scene_map/README.md)（共享固定场景地图）处于同一平级后端层；
- 默认作为 `auto` 路由中的回退候选之一，也可通过 `backend.mode: poster_independent` 显式指定；
- 适合已有稳定 ORB-SLAM3 稠密局部跟踪、希望借助分段单目几何与子图权重辅助海报重建的任务。

## 调用链与共用引擎

```text
task.execute_task()
  → task.solve_task()
    → task.reconstruct_with_poster()         # 按手调度独立进程重建
      → umi.reconstruction.local_orb         # ORB-SLAM3 两遍建图/定位
        → umi.reconstruction.estimation.fusion
          ├── alignment.py                   # 切段、尺度/重力/加速度零偏线性对齐
          ├── solver.py + graph.py           # 分段 GTSAM 图放置与基线融合
          ├── poster_initialization.py       # （可选）无连续 ORB 段时的海报初值
          └── poster.py + poster_solve.py    # 环境镜头角点 + 深度屏障 + 有限轮剔除重解
```

## 质量门槛与跨手一致性

1. **逐手位置支持**：单手联合融合后检查 `maximum_position_support_gap_s` 与留出/重投影一致性，并检查残余帧时差与可选视觉确认 ZUPT。
2. **跨手统一坐标**：双手分别转入各自的 `T_board_imu` 后，`task.solve_task()` 校验两手使用同一海报布局 `asset_hash` 且转换后重力向量夹角不超过 `poster_maximum_gravity_difference_deg`；不达标即抛出 `PosterIndependentQualityError`。

相关数学约定见[算法实现约定 · 尺度和重力对齐](../../../../docs/dev/算法实现约定.md#尺度和重力对齐)，运行与配置项见[配置参考 · poster_independent](../../../../config/README.md)。
