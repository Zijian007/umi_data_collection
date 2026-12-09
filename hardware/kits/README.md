# 设备套件

每个套件的 `kit.yaml` 指定左右相机序列号与前后镜头的内参来源，默认自动继承共享夹爪配置 [hardware/grippers/gripper.yaml](../grippers/gripper.yaml)，可跨场景复用。仅需手动维护，不需要安装或登记夹爪。

```yaml
arms:
  right:
    serial: RIGHT_CAMERA_SERIAL
    intrinsics:
      front: measured
      rear: measured
  left:
    serial: LEFT_CAMERA_SERIAL
    intrinsics:
      front: measured
      rear: measured
```

只保留实际使用的手。工作镜头参数须已按相机序列号登记，kit 只填写来源。所有夹爪共享资产（实测法兰外参 `flange_camera_*.json`、`masks/front_hand_mask.png`、指尖测距 `tag_distance`、基座 `base_tag` 默认规格与左右手 ID）统一维护在 [hardware/grippers/](../grippers/README.md)；如果某个套件或某只手有特例，可在 `kit.yaml` 顶层用 `gripper: ../../grippers/<型号>/gripper.yaml` 切换整套夹爪，或在单手 `arms.<side>.gripper` 下局部覆盖任意字段（支持把可选字段设为 `null` 关闭）。

| 字段 | 要求 |
|---|---|
| `gripper.flange_camera` | 必填（解析优先级：`kit.yaml` 单手显式覆盖 → `hardware/.registry/cameras/<序列号>/calibrations/flange_camera/` 按相机序列号自动绑定 → `hardware/grippers/gripper.yaml` 全局回退）；相机光心 ↔ 机械臂末端法兰实测外参 JSON（`T_camera_flange`），平移单位为米，可由 `tools/hand_eye_calibration` 生成并通过 `./umi-calib.sh install <flange_camera.json>` 登记 |
| `gripper.tag_distance` | 可选（默认继承 `hardware/grippers/gripper.yaml`）；ID 0/1 黑色外框边长与物理量程 `closed_mm` / `open_mm`，支持内联配置或 `.json` 路径 |
| `gripper.mask` | 可选（默认继承 `hardware/grippers/masks/front_hand_mask.png`）；自定义遮手 PNG，路径相对 `kit.yaml` |
| `gripper.base_tag` | 可选（默认继承 `hardware/grippers/gripper.yaml` 的 `size_mm` 与 `ids[arm]`）；poster_vio 用于跨相机约束的固定夹爪基座标签，ID 必须在两手间唯一，尺寸单位为 mm |
| `intrinsics.front` | 工作镜头来源：`measured`（默认）或 `factory`；选择该设备此来源的当前完整参数 |
| `intrinsics.rear` | 环境镜头来源：`factory`（默认）或 `measured`；与 front 独立选择 |

base tag 固定在不随开合运动的夹爪基座上，配置写在 kit 内（支持可选的 `extrinsic:` 外参路径覆盖）。
当前只对 poster_vio 的双手任务生效；单手跳过 base tag 检测和安装估计。
若对应相机已通过标定 E 段或 `./umi-calib.sh base-tag --install` 在 `hardware/.registry` 登记了离线 `base_tag` 外参，且 `size_mm` 与 kit 声明一致，套件解析会自动绑定该外参并在 `poster_vio` 中作为紧先验（±1° / ±2 mm，最大允许修正 5° / 1 cm）直接生效；当 `kit.yaml` 未显式覆盖 `base_tag.id` 时，会自动采用该相机已登记的物理贴纸 `tag_id`（与逻辑左右手解耦，双手时仍要求最终两手 `tag_id` 唯一）。若在 kit 中显式填写 `extrinsic: <json路径>`，则优先使用显式文件。
尚未登记离线外参时回退到在线自校准：双手的自身和跨相机观测均来自工作镜头 front；仅为在双方共同时间范围内被对方看到的标签估计并优化安装外参，该标签至少需要 3 个有效自身观测时刻提供安装初值。只看到自己的标签时不拟合安装；只看到对方而对方看不到自身时，无法仅凭 ID 和尺寸确定所需安装外参。没有有效跨手观测时不创建安装变量。

同一套件的 base tag ID 必须唯一，且不能与场景海报 ID 冲突；默认海报为 12–88，
示例使用 2/3。已配置测距时也不能占用 0/1。尺寸为黑框实测边长，白边不计。
安装变换会在任务图内带先验联合细化，修正量和自身/跨相机残差保存在质量证据中。
参数与验收边界见 [poster_vio](../../umi/reconstruction/backends/poster_vio/README.md)。

推荐在每台装机相机完成手眼标定后直接执行 `./umi-calib.sh install <flange_camera.json>` 将外参登记到 `hardware/.registry/cameras/<序列号>/calibrations/flange_camera/`（版本按相机序列号后四位命名 `flange_camera_<后四位>_<哈希>`）；原手套件只需填写相机序列号即可自动读取。当某台相机需要单独跨到另一只手使用（左右机械臂法兰绕自身 Z 轴相差 180°）时，在对应单手 `kit.yaml` 的该手下通过 `gripper.flange_camera` 显式指向 `../../grippers/flange_camera/<序列号>_<目标手>_from_<原手>_rz180.json`（详见 [hardware/grippers/flange_camera/README.md](../grippers/flange_camera/README.md)）；后续若重新 `install` 或回滚该相机的注册表 `flange_camera`，系统会自动同步刷新对应跨手派生文件，并在加载 kit 时校验派生版本未过期。外参格式与方向见[设备与坐标](../../docs/principles/设备与坐标.md#几何资产)。

需要测量两枚夹爪标签中心的实际距离时，统一在 [hardware/grippers/gripper.yaml](../grippers/gripper.yaml)（或单手 `gripper.tag_distance` 覆盖）中填写 `tag_sizes_mm: {"0": 13.0, "1": 13.0}` 以及物理量程端点 `closed_mm: 35.0` / `open_mm: 96.0`：`tag_sizes_mm` 是每枚标签黑色外框实测边长（单位 mm，不含外侧白边，两枚可不同）；`closed_mm` / `open_mm` 是夹爪全闭与全开时的两标签中心距（须满足 `0 < closed_mm < open_mm`），重建阶段据此将 `tag_distance_mm` 线性归一化为 `[0.0, 1.0]` 的 `gripper_closure`（`0.0` 全开、`1.0` 全闭）写入 `trajectory.csv`。导出阶段不读取硬件毫米配置，仅按 `config/operations/export.yaml` 的 `gripper_action_close_threshold` 将 `action.pose` 夹爪列二值化为 `0/1`。这与 AprilGrid 标定板尺寸是不同资产，不修改 `hardware/calibration_targets/aprilgrid.json`。

运行使用该相机已选定的工作镜头 KB4 内参，输出 `tag_distance_mm`。配置随运行快照冻结为 `evidence/devices/<序列号>/tag_distance.json` 并校验哈希，修改尺寸后重跑会重算三维值、复用原始角点缓存。标签中心间距与夹爪内侧开口区分输出。

```text
hardware/
├── grippers/
│   ├── gripper.yaml
│   ├── flange_camera/                    # 跨手单臂 Rz(180°) 派生外参（重装原手时自动同步刷新）
│   └── masks/front_hand_mask.png
└── kits/
    ├── dual_par3_m4cp/kit.yaml           # 双手套件：dual_<左后四位>_<右后四位>
    ├── dual_844t_m6t5/kit.yaml
    ├── single_left_844t/kit.yaml         # 单手套件：single_<手别>_<后四位>
    ├── single_right_844t/kit.yaml
    └── ...
```

批次在 `collection.yaml` 中声明 `kit: dual_844t_m6t5`（或单手如 `single_right_844t`）。每次 `run` 读取当前套件，在开始计算前解析测量并复制到运行目录 `devices/<序列号>/`，结果记录实际文件的哈希。修改文件后重跑即可，历史运行保留自己的副本。配置变更适用于下一次运行，无需编辑 `.pipeline/manifest.yaml`。

`hardware/.registry/` 管理相机档案及每个镜头、每种来源的当前参数，套件 ID 来自目录。`.example.yaml` 可作填写参考，实际配置由 `kit.yaml` 读取。

## 前后镜头独立选择来源

`measured` 使用已登记的实测内参及其配套相机–IMU 外参和时差；`factory` 使用工厂内参来源。可以组合 `front: measured`、`rear: factory`，也可以各自选择已准备好的另一来源。省略 `intrinsics` 时默认 front measured、rear factory。

| 选择 | 参数如何取得 |
|---|---|
| `front: measured` | 当前工作镜头实测整包，需先标定并 `install` |
| `front: factory` | 当前工作镜头工厂内参整包，仍须用该内参重新求解 B 并通过 C/D；需先以 factory 模式标定并 `install` |
| `rear: measured` | 当前已独立验收的环境镜头实测参数，需 `install <rear结果目录或rear_calibration.json>`；缺少时报错 |
| `rear: factory` | 优先使用当前已独立验收的工厂来源 rear；尚未登记时，使用原片工厂内参/双镜头几何与本设备 front B 推导 |

rear 工厂推导沿用 front 时差，标记 `NOT_EVALUATED`；它不等于通过 rear A/B/C/D。当前选择存在但损坏、身份或来源不符时直接报错，不会改用推导。只有实际需要环境镜头时才执行原片推导；`shared_front` 不因此增加环境镜头地图定位。

前后镜头分别选来源。正式 factory 标定须使用与其配套的 B。详见[标定指南](../../docs/02-相机标定.md#选择实测或工厂内参)。

## 更新当前参数与历史结果

通过统一的 `umi-calib.sh install <结果目录>` 登记 front 或 rear 后，自动更新该相机、该镜头、该来源的当前选择。每个组合只有一份当前参数；更新一项不会改动另一镜头或另一来源。无需再编辑 kit 的版本号或执行版本激活命令。

每次从批次 `collection.yaml` 发起 run 都重新解析当前参数，计算开始后固定本次选择。参数变化时重新核对地图与结果复用条件；需要时自动重建。历史地图和运行结果保留自己的参数副本、哈希与内部身份，已有记录不会被新安装改写。registry 只保留每个镜头、每种来源的当前安装；被替代的固定版本目录不再作为日常配置项或历史读取入口。

kit 使用 `intrinsics.front/rear` 选择参数来源，运行时读取各镜头当前登记的参数。

## 临时覆盖与检查

来源只在 kit 中逐镜头选择，没有全局覆盖开关。切换来源就修改对应镜头的 `intrinsics.front/rear`；缺失或不匹配的登记资产直接报错。

```bash
./umi-calib.sh devices
./umi-calib.sh devices --kit dual_844t_m6t5
./umi-calib.sh devices --kit single_right_844t --json
./umi-scene.sh run scenes/test_shelf/20261120_002 --show-config
```

`devices` 默认展示每个镜头、每种来源的当前参数，不展开历史版本。按 `kit.yaml` 中配置的镜头来源核对绑定（`rear: measured` 缺少已独立验收资产时直接失败；`rear: factory` 未独立标定时标明“需原片推导、未独立验收”）。JSON 保留实际参数身份供排障。检查只覆盖相机参数和选择，不代表夹爪安装资产或双镜头组合实测已验收。

## 海报采集

需要独立验收的环境镜头时，按[双镜头标定](../../docs/02-相机标定.md#双镜头标定与海报接入)完成 rear 求解与登记，再将 `intrinsics.rear` 设为对应来源。布局填写在 `poster.layout`，任务的海报开关写在批次的 `backend` 下。[场景后端配置](../../docs/03-场景配置与运行.md#选择轨迹估计后端)
