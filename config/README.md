# 命令行、配置与测量资产

本页按设备、批次、运行默认值和算法参数说明配置位置与覆盖优先级；首次上手流程见[快速开始与日常采集](../docs/01-快速开始与日常采集.md#从设备到结果)。

---

## 配置心智模型与生效顺序

配置按“谁决定、决定什么”分成三层（均随 Git 提交，所有机器一致；没有按机器区分的覆盖文件）：

| 层级 | 权威入口 | 负责内容 | 典型修改者 |
|---|---|---|---|
| 采集声明 | 根目录 [`organize.yaml`](../organize.yaml)、批次 `collection.yaml`（v3）、套件 `hardware/kits/<kit>/kit.yaml` | 归档当前任务与指令、使用手、后端、同步、海报/地图选项、相机来源与夹爪资产 | 数据采集者 |
| 项目默认与算法参数 | [`collection_defaults.yaml`](collection_defaults.yaml)、`algorithms/` | 批次默认处理策略、标定阈值、夹爪检测与重建/同步算法参数 | 算法维护者 |
| 运行与存储配置 | `operations/storage.yaml`、`operations/runtime.yaml`、`operations/viewer.yaml`、`operations/export.yaml`、`operations/app.yaml` | 数据根目录、CPU/线程预算、超时、查看器预览预算、默认导出配置与工作台监听地址（不影响结果哈希） | 工程维护者 |

- **批次与任务配置优先级**：[`collection_defaults.yaml`](collection_defaults.yaml) → 批次 `collection.yaml.processing` → `processing.takes.<take>`（后者优先，`edge_trim` 按字段逐层继承）；`umi-solve.sh` 还可用 `--backend` 单次覆盖后端。当前项目默认策略为 `audio_auto`（`kiwi`）、`map.layout: auto`（`left` 参考）、`edge_trim.enabled: true`（`1.0s`）与 `backend.mode: auto`（`auto_order: [poster_vio, poster_independent]`、`poster_vio.base_tag: true`，单手套件/单手任务默认关闭），具体值以该 YAML 为准。
- **算法参数优先级**：`config/algorithms/` 默认 YAML → 单次 `--expert-config experiment.yaml`（后者优先）。
- 已发布结果（`take.json` / `run/record.json`）会冻结当时解析后的配置与输入身份；修改默认 YAML 不会自动改写历史结果。

---

## 先查看生效配置

正式运行前可用 `--show-config` 打印合并后的配置及其每一项来源（不读取视频、不启动引擎或监听端口）：

```bash
./umi-organize.sh --show-config
./umi-solve.sh tasks/<任务>/<批次> --show-config
./umi-solve.sh tasks/<任务>/<批次> --show-config --json
./umi-calib.sh run /path/to/front --show-config
./umi-view.sh <任务> --port 9092 --show-config
./umi-export.sh --show-config
./umi-app.sh --show-config
```

`umi-solve` 的 `--show-config` 摘要输出后端、任务覆盖、地图、同步、基座标签、与默认不同的参数及执行资源；`--show-config`、`--status` 与 `--dry-run` 互斥。

---

## 运行与查看器默认值

`umi/config/operational_settings.py` 读取 `config/operations/` 下的纯运行与查看器预算（均不参与结果哈希）；单次运行通过命令行选项或环境变量调整，无需修改 YAML：

| 文件 | 核心参数与当前初始值 | 对缓存的影响 |
|---|---|---|
| [storage.yaml](operations/storage.yaml) | `data_root`（统一派生 `<data_root>/raw`、`<data_root>/tasks`、`<data_root>/datasets`，支持 `UMI_DATA_ROOT` 环境变量覆盖） | 不影响算法结果哈希与复用 |
| [organize.yaml](../organize.yaml)（根目录） | `task.id`、`task.arm`（`left`/`right`/`dual`，自动匹配 `hardware/kits/` 套件）、`task.instruction`、`run.mode`（`auto`/`web`）、`archive.pairing/mapping` 与 `web.*` | 不影响已归档批次与算法缓存 |
| [runtime.yaml](operations/runtime.yaml) | `solve_jobs: 4`；解码 8 线程、求解 OpenCV 4 线程、标定 1 线程；`video_hwaccel: auto`（可用时自动启用 NVIDIA `h264_cuvid`/`h264_nvenc` 硬编解码，支持 `UMI_VIDEO_HWACCEL` 覆盖）；标定默认预留 1 核、上限 24 worker；双手并行需每手 ≥ 4 核；SLAM 超时 `floor(帧数/30)×16 + 300` s，地图导出 180 s | 不影响算法结果哈希与复用 |
| [viewer.yaml](operations/viewer.yaml) | `127.0.0.1:9092`（默认打开 `<data_root>/tasks`）；解码并发 2、预览并发 2（待处理上限 4）；内存帧缓存 64；预览 720 宽、1500 kbps、CRF 12、GOP 30；单图最多显示 50,000 点 | 尺寸/画质仅影响 `$XDG_CACHE_HOME/umi-view` 查看器预览缓存 |
| [export.yaml](operations/export.yaml) | `python: ""`（默认优先 `UMI_EXPORT_PYTHON`，回退 `PATH` `python3`）；默认聚合导出至 `<data_root>/datasets/<任务>`（自动增量复用未改动 MP4）；`fps: 30`；`lerobot_version: v2.1`；`image_size_px: 384`；`max_linear_speed_m_s: 0.20`；`max_angular_speed_deg_s: 60.0` | 不影响重建结果哈希 |
| [app.yaml](operations/app.yaml) | 本地工作台 `./umi-app.sh` 监听 `127.0.0.1:9090`；作业数据库与日志默认 `~/.cache/umi-app`（`UMI_APP_CACHE` / `--cache-dir` 覆盖） | 不影响任何数据与缓存 |

解析顺序为 **项目 YAML → 环境变量（如 `UMI_OPENCV_THREADS`、`UMI_VIDEO_HWACCEL`、`UMI_EXPORT_PYTHON`）→ CLI 显式参数**。固定硬件与图像协议常量（X3 原片尺寸、原生标定半幅 `1920×1920`、ArUco 字典与 ID 约定、丢帧与 IMU 覆盖容差）定义于 [`umi/core/frame.py`](../umi/core/frame.py)。

---

## 算法参数与专家覆盖

各流程算法 YAML 的分工与覆盖方式：

| 配置文件 | 覆盖路径 / 消费入口 | 主要管理内容 |
|---|---|---|
| [calibration.yaml](algorithms/calibration.yaml) | `umi-calib.sh run / verify / recheck`（支持 `--expert-config`） | AprilGrid 采样、PnP、factory MEI→KB4 检查、D 静止窗口与 A/B/C/D 验收阈值；`trajectory_validation.config` 可指向 C 段重建覆盖 |
| [common.yaml](algorithms/reconstruction/common.yaml) | 顶层扁平参数组（`video` / `orb` / `imu` / `alignment` / `visual` / `solver` / `zupt` / `poster` / `base_tag` / `poster_independent` / `segment_engine` / `gripper_tags` / `recording_pairing` / `recording_preflight`，`umi-solve`、`segment` 与标定 C 共用） | 视频处理、ORB 参数、`imu.noise`（同时作用于标定 B 与融合）、运动段对齐、`poster` 几何门限、`base_tag` 跨手先验、`poster_independent` 门限、夹爪标签检测与测距参数、配对容差与预检参数（`schema_version: 5`） |
| [scene_map.yaml](algorithms/reconstruction/scene_map.yaml) | `scene_map.*` | 建图与尺度校验（`mapping_alignment` / `mapping_placement` / `mapping_poster_scale`）、正向定位与双向补全（`localization` / `reverse_fill`）、固定地图融合权重与局部回退门槛 |
| [poster_vio.yaml](algorithms/reconstruction/poster_vio.yaml) | `poster_vio.*` | 多标签鲁棒初始化、关键帧选帧、自然特征跟踪（`frontend`，`flow_backend: auto` 默认首轮稀疏 `lk_cpu`、有显卡时遇盲区按需升级 `dis_cuda`）/重关联（`revisit`）、有限轮剔除、留出集验收与工作镜头局部桥接 |
| [kiwi.yaml](algorithms/audio_sync/kiwi.yaml) / [specialist.yaml](algorithms/audio_sync/specialist.yaml) | `collection.yaml.processing.sync.algorithm` 选择；全团队统一修改 YAML | 音频指纹投票/GCC-PHAT（`* _hz` / `_samples` / `_frames` / `_bins` 显式单位字段）与音量包络互相关参数，参数快照参与 `sync.json` 复用 |

### `--expert-config` 示例

场景 `--expert-config` 支持覆盖 `schema_version: 5` 扁平重建参数树（最大嵌套 3 层，如 `video`、`orb`、`imu`、`alignment`、`visual`、`solver`、`zupt`、`poster`、`base_tag`、`poster_independent`、`segment_engine`、`gripper_tags`、`recording_pairing`、`recording_preflight`、`scene_map`、`poster_vio`；YAML 1.2，拒绝未知字段、重复键与 NaN/Inf）。修改注释或覆盖文件路径不触发重算；修改算法代码或重编 ORB/GTSAM 后需加 `umi-solve.sh --force`。

<!-- check: scene-expert -->
```yaml
# experiment.yaml
video:
  size_px: 960
solver:
  node_stride: 3
scene_map:
  localization:
    minimum_localized_fraction: 0.6
```

```bash
./umi-solve.sh tasks/<任务>/<批次> --expert-config experiment.yaml --show-config
./umi-solve.sh tasks/<任务>/<批次> --backend poster_vio --expert-config experiment.yaml --show-config
```

---

## 视频处理参数

[`common.yaml`](algorithms/reconstruction/common.yaml) 的 `video` 统一控制从 **3840×1920 原始 INSV** 抽取镜头视频的规格（默认从 1920×1920 标定半幅中心裁取 1440×1440、每 2 帧取 1 帧、输出 720×720 H.264 `yuv420p` MP4；当 `codec: libx264` 且 `runtime.video_hwaccel` 允许硬件加速时自动使用 `h264_cuvid` → `h264_nvenc`，否则回退 `libx264`）：

```yaml
video:
  crop_size_px: 1440      # 原生半幅内的方形裁切边长，2–1920 的偶数
  crop_offset_x_px: 0     # 相对居中的偏移（正数向右/下），不得越出标定区域
  crop_offset_y_px: 0
  frame_step: 1           # 每 N 个原片帧取 1 帧，派生帧率为 (60000/1001)/N（60fps 原片下默认 1 → 约 60fps）
  size_px: 720            # 输出正方形边长（偶数，不超过 crop_size_px）
  resize_filter: area     # area / bilinear / bicubic / lanczos / neighbor
  codec: libx264          # libx264 (H.264) 或 libx265 (HEVC)
  pixel_format: yuv420p   # yuv420p 或 yuv444p
  crf: 10
  preset: medium
  keep_audio: false
  audio_bitrate_kbps: 128
```

镜头视频用于 ORB 输入、结果查看和导出。裁切与缩放会同步换算工作/环境镜头的 SLAM 内参与遮手图（KB4 畸变系数与相机–IMU/TCP 外参保持不变），完整参数写入 `take.json` 的 `inputs.trajectory_parameters.video` 与各手 `frame_geometry`。

---

## 环境海报与资产边界

### 环境海报参与任务融合

在批次 `collection.yaml`（v3）的 `processing.poster.layout` 声明布局文件（省略且需要海报时默认使用项目海报，显式 `null` 表示禁用）：

<!-- check: collection -->
```yaml
schema_version: 3
capture:
  kit: kit_001
  arms: [left, right]
  description: 海报采集
processing:
  poster:
    layout: ../../hardware/environment_poster/poster_1000x1500mm_7x11_tag100mm/poster_1000x1500mm_7x11_tag100mm.json
  backend:
    mode: scene_map
    scene_map:
      poster_constraint: staged
```

- `poster.detection` / `corners` / `acceptance` / `culling` / `rear_rotation_refinement` 集中管理环境海报的几何筛选、像素权重、局部标准差门槛（默认 0.05m / 5°）、有限轮异常剔除（默认上限 15%）与后镜头安装微调先验。两种海报融合后端对实测 `rear` 固定相机–IMU 旋转。
- 建图阶段的海报尺度检查与修正由 `processing.map.poster_scale`（`off` / `diagnose` / `correct`）配合 `scene_map.mapping_poster_scale` 控制。
- 夹爪测距默认策略在 `common.yaml` 的 `gripper_tags` 下（[同步与夹爪测量指南](../docs/05-任务同步与夹爪测量.md)）；实测夹爪资产位于套件目录；相机参数按前后镜头来源从 `hardware/.registry/` 解析并在每次运行冻结（[套件配置说明](../hardware/kits/README.md#前后镜头独立选择来源)）。

## 配置维护与实现位置

新增参数须放在实际消费它的流程节点并附完整单位/取值/调参注释。算法参数模型与校验分别定义于 [`umi/config/parameter_models.py`](../umi/config/parameter_models.py) 与 [`umi/config/reconstruction.py`](../umi/config/reconstruction.py)，统一加载与指纹快照由 [`umi/config/loader.py`](../umi/config/loader.py) 与 [`umi/solve/collection/resolve.py`](../umi/solve/collection/resolve.py) 负责。运行解释器优先读取 `UMI_PY`。
