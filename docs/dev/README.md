# 代码维护

[文档导航](../README.md) · [分层结构](#分层结构) · [缓存与复用](#缓存与复用) · [验证](#验证) · [当前待办](#当前待办)

配置和资产的职责见[权威来源](SSOT与权威来源.md)，变换方向、时钟与优化变量见[算法实现约定](算法实现约定.md)。

## 从入口沿流程阅读

命令入口负责参数解析与调度。标定、场景和单条录像使用 `umi.apps`，查看器从 `umi.viewer` 启动。

| 流程 | 阅读入口 |
|---|---|
| 标定 | [标定代码指南](../../umi/calibration/README.md)：`umi/apps/calib.py` → `calibration/workflow.run()` / `verify()` |
| 轨迹解算 | [场景代码指南](../../umi/solve/README.md)：`umi/apps/solve.py` → `scene/schedule.run()` → `scene/schedule.run_episodes()` 与按需地图绑定 |
| 任务后端 | `scene/episode/run.run_episode()` → `scene/episode/routing.choose()` → [scene_map](../../umi/reconstruction/backends/scene_map/README.md) / [poster_independent](../../umi/reconstruction/backends/poster_independent/README.md) / [poster_vio](../../umi/reconstruction/backends/poster_vio/README.md)（`auto` 由 `_AutoRoute` 按顺序尝试） |
| 本地 ORB 重建 | `scene` 回退或前摄标定 C 调用 `local_orb/reconstruct.reconstruct_prepared()` → `attempts.run_attempts()`。环境检查用 `python -m umi.apps.check`。[重建指南](../../umi/reconstruction/local_orb/README.md) |
| 共用估计与因子 | [estimation 代码指南](../../umi/reconstruction/estimation/README.md)：三个后端及 `local_orb/` 共用的惯性、初始化、对齐与因子原语 |
| 三维查看 | [查看器代码指南](../../umi/viewer/README.md)：`viewer/server.main()` → `viewer/recordings.RecordingCatalog` → 浏览器播放状态 |
| 数据导出 | [导出模块指南](../../umi/export/README.md)：`umi/apps/export.py` → `export/dataset.export_dataset()` → `export/episode.load_episode()` |
| 共用视觉 | [视觉代码指南](../../umi/perception/README.md)：录像准备、ORB 建图/定位、海报检测 |
| 相机数据 | [extraction.py](../../umi/devices/x3/extraction.py) 提取时间戳和 IMU；[frame.py](../../umi/core/frame.py) 定义录制几何、裁剪、帧率和时钟约定 |
| 设备选择 | [registry.py](../../umi/devices/registry.py) 读取内部序列号、选择标定与夹爪并核对哈希 |

`workflow.py` 展示顺序、阶段衔接与失败收尾；阶段函数返回具名结果。标定的 `acceptance.py` 决定验收，`result_io.py` 保存和校验记录，`reports.py` 只负责展示；第三方进程、依赖与日志在 `pipeline/runtime.py`，Basalt 适配在 `solve/basalt.py`。场景发布和报告在 `scene/episode/publish.py`，运行审计在 `store/runs.py`，阶段缓存在 `umi/store/cache.py`；`umi/perception/video/decode.py` 一次解码向多个检测器分发帧。标定的完整数据流、状态、恢复与登记契约见[标定架构与验证](标定架构与验证.md)。

## 分层结构

一次采集任务从 `scene/episode/run.py` 进入。场景负责批次、地图版本、候选顺序与发布。重建代码集中在 `reconstruction/`，其中 `backends/` 实现三个可选后端，`local_orb/` 从单条录像建图与定位，`prepare_recording.py` 准备原片数据，`estimation/` 提供共用的地图几何与融合。查看器通过 `store/` 读取已发布的轨迹结果。

`umi/` 按依赖方向分层，上层可以依赖下层，下层不得依赖上层。[`.importlinter`](../../.importlinter) 声明这些层，CI 用 `lint-imports` 检查；类型标注专用导入（`if TYPE_CHECKING:`）不计入。

| 层（上 → 下） | 目录 | 职责 |
|---|---|---|
| apps | [umi/apps](../../umi/apps) | 命令入口 `calib.py`、`solve.py`、`export.py`、`eval.py` 与环境自检 `check.py` |
| viewer / export | [umi/viewer](../../umi/viewer) · [umi/export](../../umi/export) | 只读 `store/`：查看器提供浏览器播放与地图预览，导出模块将已发布双手结果导出为 LeRobot 数据集；两者同层且不互相依赖 |
| calibration | [umi/calibration](../../umi/calibration) | 标定与验收流程 |
| solve | [umi/solve](../../umi/solve) | 批次准备、take 清单、地图、后端选择与轨迹发布 |
| backends | [umi/reconstruction/backends](../../umi/reconstruction/backends) | scene_map、poster_independent、poster_vio 的观测到轨迹流程 |
| local_orb | [umi/reconstruction/local_orb](../../umi/reconstruction/local_orb) | 本地 ORB 建图、重定位、选轮与融合工作进程 |
| orb_mapping | [umi/reconstruction/orb_mapping.py](../../umi/reconstruction/orb_mapping.py) | ORB 地图候选、定位、米制化和放置 |
| recording | [umi/reconstruction/prepare_recording.py](../../umi/reconstruction/prepare_recording.py) | 原片时间戳、IMU、镜头视频和准备缓存 |
| estimation | [umi/reconstruction/estimation](../../umi/reconstruction/estimation) | 数值算法：`fusion/`（独立视觉惯性融合）、`fixed_map/`（固定地图融合与海报尺度）、`poster_factors.py`（共用海报因子）、`inertial.py` |
| backend_result | [umi/reconstruction/backend_result.py](../../umi/reconstruction/backend_result.py) | 后端轨迹、独立帧网格、输出坐标和验收证据 |
| evaluation | [umi/evaluation.py](../../umi/evaluation.py) | 已发布双手轨迹与实测固定夹具参考的比较 |
| store | [umi/store](../../umi/store) | 批次磁盘布局、阶段缓存 `StageCache`、场景和独立录像结果读取和 TUM 轨迹读写 |
| perception | [umi/perception](../../umi/perception) | 解码、录像准备、ORB 建图/定位、海报检测与 PnP、音频同步 `audio/`、夹爪标签 `gripper/` |
| devices | [umi/devices](../../umi/devices) | X3 原片读取 `x3/`、相机登记表、标定资产与来源、标定选择 `camera_selection.py` 与夹爪资产 `gripper_assets.py` |
| config | [umi/config](../../umi/config) | 配置加载、参数模型、`collection.yaml` 与场景参数 schema、运行与用户设置 |
| infra | [umi/infra](../../umi/infra) | 路径、终端、通用文件读写、缓存读写与复用范围、内容哈希、并发与进程执行 |
| core | [umi/core](../../umi/core) | 位姿几何、时间轴、录制帧约定和使用手校验 |

环境镜头标定和场景共同调用 `reconstruction/prepare_recording.py`。标定 C 的独立录像入口、`poster_independent` 和 `scene_map` 的单手回退复用 `local_orb` 的重建。

安装资源（conda 环境锁、ORB-SLAM3 补丁与构建脚本、Basalt 预编译包）在顶层 [setup/](../../setup)，不属于 Python 包；KIWI 许可与改编说明在 [第三方来源](PROVENANCE.md#kiwi)。

### 新增代码放哪里

- 位姿几何、时钟换算和录制规格等公共约定放 `core/`。通用文件读写在 `infra/files.py`，TUM 轨迹读写在 `store/tum.py`。
- 设备或标定文件的读写放 `devices/`。提取图像和音频观测放 `perception/`，求解与验收数值放 `estimation/`。
- 场景重建默认参数按 `config/algorithms/reconstruction/common.yaml` 与各后端独立配置分组（`schema_version: 5`）。估计器接收 `umi/config/parameter_models.py` 中按用途定义的类型，例如 `PosterVioParameters`。算法无需读取 YAML 或逐字段查找配置。
- 场景编排和发布放 `scene/`，标定编排放 `calibration/`，后端专用求解放 `reconstruction/backends/`；命令行参数与输出格式放 `apps/`。
- 跨层引用前先看 `lint-imports` 是否通过；需要反向依赖时，通常说明该代码应下移一层。

### 融合工作进程

重建阶段调用 `execute(FusionRequest, ...)`，在一次性的 spawn 工作进程里执行 `fuse()`。GTSAM 的 Python 绑定在优化期间持有 GIL，工作进程让左右手融合能并行，同时支持 `--cores` 的 CPU 绑定、nice 和崩溃隔离。stdout/stderr 写入 `logs/fuse.log`。输入、输出与失败诊断（`alignment_failure.json`、`poster_failure.json`）通过文件交换。 [fusion_runner.py](../../umi/reconstruction/local_orb/fusion_runner.py)

## 缓存与复用

缓存和结果复用**只依据数据输入**：原片内容、所选标定与资产、参数与配置。代码和外部引擎的版本不参与判断，也不需要维护任何源文件清单。

- 场景算法或引擎变化后，用 `umi-solve.sh --force` 重算实际执行的阶段。场景运行和直接调用 `scene/maps/build.py` 的 `build_version(force=True)` 都通过 `infra/cache.py` 设定复用范围。运行开始前的缓存会跳过，同次运行生成的缓存可以复用。建图重试用 `StageCache.stage(refresh=True)` 重做指定阶段。标定用 `umi-calib.sh run --recompute` 建立新版本。
- 结果、地图清单、本地重建设置和标定记录写入 `code_revision`（git 提交号及 `umi/` 是否有未提交改动），只用于追溯。
- `infra/provenance.py` 统一计算文件 SHA256、生成资产哈希清单，并核对文件路径和内容完整性。数组缓存通过 `infra.cache` 的 `read_npz_cache()` 和 `write_npz_cache()` 读写。完成标记记录输入身份和数组文件哈希，输入身份按 JSON 规范形式比较。

## 参数管理

见 [统一参数配置](../../config/README.md)。数值默认值写在 `config/*.yaml`，不可变模型位于 `umi/config/parameter_models.py`，加载、校验、覆盖和快照位于 `umi/config/loader.py`。文件内容哈希、规范 JSON 哈希与 git 提交号集中在 `umi/infra/provenance.py`；设备登记、场景和标定共用同一实现。workflow 加载一次，向阶段传递不可变参数。修改参数后同时核对复用、报告与默认数值回归。

## 命名和终端约定

外围代码使用 `request`、`camera_serial`、`keep_work`、`return_code`、`reason`、`error`。数学符号使用对应领域的惯例。场景日常流程统一为手写 kit.yaml/collection.yaml、放置视频，再执行 run；内部自动登记逻辑位于 ingest.py，无独立登记 CLI。历史 JSON 与第三方接口继续按各自协议读取，例如 `serial` / `why`、`subprocess.returncode`。

[terminal.py](../../umi/infra/terminal.py) 统一输出格式，调用为 `runtime.console.write(...)`。阶段负责进度，报告负责结果；标签依次表示工具、录像、步骤、重建次数和执行状态。标定验收 `PASS` / `FAIL` 与执行“完成 / 失败”分别展示。引擎原始日志保留原文。

`infra.execution.run_to_log()` 负责启动子进程和重定向日志。`run_stage_command()` 为重建阶段提供带阶段名的错误，标定的 `pipeline.runtime.run_calibration_command()` 提供心跳和退出码。

## 验证

完成[快速开始与日常采集](../01-快速开始与日常采集.md)与标定组件安装后，可直接通过根目录的统一脚本一键测试：

```bash
./test.sh        # 一键测试：主单元测试 (unittest，含宽度映射) + 前端测试 (node)
./test.sh --all  # 包含 CLI check 运行时检查、KB4 C++ 数值回归与架构分层检查
./test.sh --quick  # 快速内循环：数值、schema、时序与缓存契约测试
./test.sh --unit test_local_orb test_devices_and_versions  # 运行两个主题模块
./test.sh --unit test_local_orb.RearCalibrationTests test_devices_and_versions.InventoryTests
./test.sh --unit test_operational_settings.ConfigTests.test_yaml_rejects_duplicate_keys_at_any_level
```

全量和快速档按主题模块并行执行，默认最多 8 个 Python worker。可用
`UMI_TEST_JOBS=1 ./test.sh --unit` 恢复串行，或设置更适合本机资源的 worker 数量。

也可分项执行各环境原生命令：

```bash
PYTHONPATH=. .deps/calib_env/bin/python -m unittest discover -s tests -q
node --test tests/js/viewer.test.mjs tests/js/umi_app.test.mjs
./test.sh --checks
```

Node 只用于查看器前端测试，运行查看器不需要 Node。Python 测试覆盖输入、标定验收、流程、复用、重建协议、产物布局与查看器；涉及求解器和 SLAM 的单元测试使用替代引擎。真实录像端到端回归和独立误差评估需另外记录输入、设备标定、版本及结果。

`--quick` 从主题模块中选跑数值、配置、时序和接口契约类。`--unit` 默认运行全部 Python 测试，也可按 `test_模块`、`tests.子包.test_模块` 或追加 `.测试类[.方法]` 选跑。

仓库的轻量 CI 位于 `.github/workflows/quality.yml`：使用 Python、Ruff 和 import-linter 检查源码语法、代码规范与依赖分层，不依赖 GTSAM、OpenCV、SLAM 或真实录像。完整算法回归仍使用本机 `.deps` 环境执行 `./test.sh --quick`、`./test.sh --unit` 和必要的 `./test.sh --all`。

### 黄金回归

单元测试使用替代引擎，不能证明真实录像上的数值不变。改动求解、融合、检测或流程编排时，用 [tests/golden/golden.py](../../tests/golden/golden.py) 在保留批次 `tasks/test_shelf/20261120_002` 上对三个后端做端到端比对：

```bash
.deps/env/bin/python tests/golden/golden.py prepare            # 用硬链接生成 tasks/golden_<后端>/ 三个变体
.deps/env/bin/python tests/golden/golden.py run                # 依次重算，三个后端约 10 分钟
.deps/env/bin/python tests/golden/golden.py snapshot ~/umi_golden/new
.deps/env/bin/python tests/golden/golden.py compare ~/umi_golden/base ~/umi_golden/new
```

流水线是确定性的：同一代码从零运行两次，三个后端的轨迹逐位一致（ORB-SLAM3 使用离线同步模式）。因此默认容差为 0.1 mm / 0.01°，纯重构应得到 0.0；算法改动若有意改变结果，先确认差异再更新基线快照。`tasks/golden_*/` 已被 git 忽略。

复用测试夹具时导入模块或独立 fixture，避免把其他文件的 `TestCase` 类直接导入测试模块顶层：unittest 会再次收集该类。查重应比较源码文件、类和方法；仅按测试 ID 检查会漏掉 `tests.test_x` 与 `test_x` 的别名重复。

## 文档怎么维护

[用户文档导航](../README.md)面向采集和排障。每项现行行为在对应页面维护，其他页面用链接指向该说明。

| 内容 | 维护位置 |
|---|---|
| 首次安装、日常主线与 Organizer 交接 | [01 快速开始与日常采集](../01-快速开始与日常采集.md) |
| 标定录制、求解、验收和登记 | [02 相机标定](../02-相机标定.md) |
| 场景/批次选项、配对、建图专题和排障 | [03 场景配置与运行](../03-场景配置与运行.md) |
| 查看器、结果字段与 LeRobot 导出 | [04 结果查看与导出](../04-结果查看与导出.md) |
| 任务指令、双手同步与夹爪测量 | [05 任务同步与夹爪测量](../05-任务同步与夹爪测量.md) |
| 资产目录、版本、坐标约定 | [设备与坐标](../principles/设备与坐标.md) |
| 算法过程与当前验证边界 | [算法原理](../principles/算法原理.md) |
| 内部模块职责和引擎输出 | 对应 umi 模块 README |
| 第三方代码、预编译程序与改编来源 | PROVENANCE.md |
| 改动过程与验证证据 | git 提交说明（不另存文档） |

配置样例只在主流程保留必要示例，完整字段定义链接到对应参考。移动章节时同步本地链接与锚点；检查 shell 示例与当前 CLI 的参数一致。源码或功能变更后更新说明，避免在多个操作页面分别追加同一条兼容提示。

## 当前待办

- 扩展真实录像回归的录像覆盖，并记录标定 ID、引擎版本、耗时及重复运行波动。
- 独立测量相机到 TCP 的几何，验证目前使用的 CAD 名义值。
- 为需要输出夹爪开口的套件补做像素到毫米的宽度标定。
- 对 `poster_vio` 做实拍精度和资源基准验证，再评估动态物体筛除、滑窗边缘化和 GPU 加速。
- 原生多板环境海报支持（配合 [`poster_600x900mm_6x7_tag70mm_left/`](../../hardware/environment_poster/poster_600x900mm_6x7_tag70mm_left/) 与 [`poster_600x900mm_6x7_tag70mm_right/`](../../hardware/environment_poster/poster_600x900mm_6x7_tag70mm_right/)）：在 `poster_vio` 因子图中为每张环境板引入独立 6DoF 位姿节点 `T_world_board_k`（以主板为世界系原点），通过跨板共视帧、IMU 预积分桥接与跨臂 `base_tag` 联合求解板间相对位姿（支持同批次多 take 共享 `T_world_board_k`），并在 `collection.yaml` 支持多布局声明与 ID 互斥校验。
- 明确仓库许可证及对外分发说明。

实时预览、任务卡和上传属于后续范围。软件回归结果和现场精度证据分别记录。
