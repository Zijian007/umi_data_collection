# 数值估计与共用因子原语（`umi/reconstruction/estimation`）

本目录放置重建后端、局部 ORB 重建与标定验证共用的底层数学实现，不包含 CLI、磁盘缓存或场景调度代码（`.importlinter` 禁止下层依赖 `backends/`、`local_orb/` 或 `scene/`）。

## 与三个平级后端的边界

三套任务后端位于 [`../backends/`](../backends/)，彼此独立且禁止互相导入（由 `.importlinter` 的 `backends_independent` 契约强制检查），均通过单向依赖调用本层组件：

- [`poster_vio`](../backends/poster_vio/README.md) 使用 `inertial.py`、`conditional_inertial.py`、`metric_initialization.py`、`poster_factors.py`、`constraint_quality.py`、`base_tag.py`；
- [`poster_independent`](../backends/poster_independent/README.md)（经 `local_orb/`）使用 `fusion/`、`inertial.py`、`conditional_inertial.py`、`poster_factors.py`、`map_information.py`（SO(3) 原语位于 `umi/core/geometry.py`）；
- [`scene_map`](../backends/scene_map/README.md)（与 `orb_mapping.py`）使用 `fixed_map/`、`inertial.py`、`poster_factors.py`、`constraint_quality.py`、`base_tag.py`。

## 模块地图

```text
umi/reconstruction/estimation/
├── models.py                  公共数值模型（时间轴与请求元数据）
├── base_tag.py                跨后端与标定共享的基座标签凸多边形校验、前向视场与双层筛选原语
├── inertial.py                IMU 静止零偏初值、分段预积分与 GTSAM 惯性因子链
├── conditional_inertial.py    固定关键帧端点间的条件惯性恢复（局部 ImuFactor + 随机游走）
├── metric_initialization.py   已知米制位姿的陀螺/重力/零偏拟合（含 Huber-IRLS 鲁棒分支）
├── poster_factors.py          海报角点、自然特征、深度屏障与跨手基座标签因子（C++/Python 双轨）
├── map_information.py         ORB 像素信息矩阵向地图因子位姿坐标的协方差传输
├── constraint_quality.py      融合尺度一致性、位置支持与缺口检验
├── fusion/                    单目分段尺度/重力对齐（alignment.py）、分段融合图（graph.py / solver.py）与海报联合对齐
└── fixed_map/                 固定场景地图尺度/可观测性/放置（geometry.py）、场景融合（fusion.py）与海报约束（poster.py）
```

详细数学公式、GTSAM 变量前缀与 Jacobian 推导见[算法实现约定 · 核心数学模型与代码对照](../../../docs/dev/算法实现约定.md#核心数学模型与代码对照)。
