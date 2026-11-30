# 固定场景地图与视觉惯性融合后端（`scene_map`）

在已有批次级固定场景地图版本时，在冻结的场景坐标系中完成正/反向重定位与视觉惯性融合，使同一地图版本下的多段任务共享世界坐标。统一入口为 `task.execute_task()`（依次调度 `task.solve_arm()` 与 `task.finish_task()`）。

## 适用场景与定位

- 与 [poster_vio](../poster_vio/README.md)（任务内联合 VIO）和 [poster_independent](../poster_independent/README.md)（逐手独立 ORB + 海报）处于同一平级后端层；
- 需要同一工作区内的多条任务轨迹位于同一固定三维场景坐标时使用，或由 `auto` 在命中已建场景地图时优先尝试。

## 包职责与调用链

```text
task.py          execute_task() / solve_arm() / reconstruct_arm_in_scene() / finish_task() / reconstruct_local_fallback()
localization.py  localize_with_cache()               # 重定位结果哈希缓存 + 双向定位恢复调用
diagnostics.py   visual_gaps() / save_no_visual_slices()  # 视觉定位缺口统计与诊断切片导出
```

底层数值与几何实现分别位于：
- 建图尺度与放置、双向重定位恢复策略：`umi.reconstruction.orb_mapping` 与 `umi.reconstruction.estimation.fixed_map.geometry`；
- 固定场景系 GTSAM IMU 融合：`umi.reconstruction.estimation.fixed_map.fusion`；
- 可选场景系叠加海报约束（`staged` / `joint` / 双手联合 `refine_shared_poster_pose`）：`umi.reconstruction.estimation.fixed_map.poster`。

相关专题见[场景配置与运行 · 固定场景地图与多轮建图](../../../../docs/03-场景配置与运行.md#固定场景地图与多轮建图)、[算法实现约定 · 共享场景：建图、定位和融合](../../../../docs/dev/算法实现约定.md#共享场景建图定位和融合)。
