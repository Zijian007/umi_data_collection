# 日常采集、处理与导出 SOP

面向已完成首次环境安装、相机标定与套件配置的日常采数与训练流程（首次搭建见[快速开始与日常采集](01-快速开始与日常采集.md)）。以下命令均在仓库根目录执行。

[文档导航](README.md) · [命令行参数参考](命令行参数.md) · [场景配置与排障](03-场景配置与运行.md) · [结果查看与导出](04-结果查看与导出.md)

---

## 1. 一分钟心智模型与统一目录

全流程只需要记住 **5 个概念** 和 **3 个目录**：

| 概念 | 含义 | 日常怎么用 |
|---|---|---|
| **任务（`task`）** | 一个训练目标（如 `20261211_right_WeiTa`），**固定唯一手别**（`left`/`right`/`dual`） | 贯穿全流程的唯一主键：`raw/<任务>` → `tasks/<任务>` → `datasets/<任务>`，4 个脚本都直接传 `<任务名>` |
| **套件（`kit`）** | 相机序列号与标定/手眼外参的绑定（位于 `hardware/kits/`） | **平时不用记相机尾号**：在 `organize.yaml` 写 `task.arm: right\|left\|dual` 自动匹配该手别全部相机 |
| **批次（`batch`）** | 系统按「套件 + 录制日期」自动划分的子目录（`YYYYMMDD_NNN`） | **平时不用手动建也不用记编号**：`solve / view / export` 传 `<任务名>` 会自动覆盖全部批次 |
| **`take`** | 一次完整操作录制（单手 1 段、双手 2 段 `.insv`） | `umi-solve.sh` 的并行与质检单位；废片可在 `umi-view.sh` 一键软排除 |
| **`episode`** | 通过求解且未被排除的 `take` 导出进 LeRobot 数据集后的样本 | 与下游 OpenPI / LeRobot 训练一一对应 |

所有数据统一存放在 [`config/operations/storage.yaml`](../config/operations/storage.yaml) 的 `data_root` 下（可通过环境变量 `UMI_DATA_ROOT` 临时切换）：

```text
<data_root>/
├── raw/<任务名>/                # 1. 相机 SD 卡拷出的原始 .insv
├── tasks/<任务名>/<批次>/       # 2. 归档后的采集批次、轨迹解算结果与三维查看目录
└── datasets/<任务名>/           # 3. 按任务全批次聚合导出的 LeRobot 训练数据集
```

## 2. 端到端流程图

```mermaid
flowchart LR
    A["1. 拷卡入 raw/任务名"] --> B["2. umi-organize.sh\n格式校验·去重·按套件归档"]
    B --> C["3. umi-solve.sh 任务名\n轨迹解算·自动标出可疑样本"]
    C --> D["4. umi-view.sh 任务名\n抽检异常 take·软排除废片"]
    D --> E["5. umi-export.sh 任务名\n全批次聚合·增量复用 MP4 导出"]
    E --> F["6. 下游训练\n粘贴终端输出的 data.path/cameras"]
```

> 以上 5 步也可以全部在浏览器里完成：`./umi-app.sh` 启动本地工作台（默认 `http://127.0.0.1:9090`），任务总览直接标出每个任务的下一步（待归档 / 待求解 / 待导出），归档预览、求解与导出进后台队列并显示等价命令，与命令行完全互通，详见 [UMI 工作台](../tools/umi_app/README.md)。

---

## 3. 场景 A：新开一个采集任务

### 第 1 步：拷贝原片到 `raw/<任务名>/`

将 Insta360 X3 录制的原始 `.insv`（**360 视频 4K60** 模式，保留原始文件名，勿经 Studio 剪辑或转码）直接放入：

```text
<data_root>/raw/<任务名>/
```

### 第 2 步：配置任务并归档（`umi-organize.sh`）

编辑仓库根目录 [`organize.yaml`](../organize.yaml) 顶部的 3 行日常配置（`task.id`、`task.arm`、`task.instruction`）：

```yaml
task:
  id: 20261210_new_task_right
  arm: right                    # right | left | dual（自动匹配 hardware/kits/ 下全部对应套件）
  instruction: Pick up the object and place it into the basket.
```

运行归档：

```bash
./umi-organize.sh
```

- **自动发现全部同手别相机**：只需填 `task.arm: right | left | dual`，程序会自动扫描 `hardware/kits/` 下全部对应手别的套件（例如右手 4 台相机无需手写尾号列表；仅在需要限定子集时才取消注释 `paths.kit`）。
- **自动过滤、拆批与醒目告警**：自动按内容哈希跳过已归档原片与重复副本；自动跳过非 4K60 误录文件并红字提示；若目录中混入未在当前套件集合里的相机，提交确认前会黄字醒目提示并推荐匹配套件名；多套件或跨天原片自动按「套件 + 录制日期」拆为独立批次（跨午夜 ≤ 30 分钟的连续录制自动豁免不误拆）。核对终端计划并输入 `y` 确认提交（源文件保留不删除）。
- **防串台校验**：传入新任务名或原片目录名与 `organize.yaml` 的 `task.id` 不一致时，须在命令行同时提供 `--arm` 与 `--instruction`；同任务历史批次若已有不同手别，会直接拦截阻断。

### 第 3 步：轨迹解算与异常初筛（`umi-solve.sh`）

```bash
./umi-solve.sh <任务名>                    # 单个任务全批次增量求解
./umi-solve.sh <任务1> <任务2>             # 一次传多个任务（日志与抽检清单自动带 任务/批次/take 前缀）
```

命令支持直接传 `<任务名>`（自动展开该任务下全部批次），依次完成原片预检、同步、无地图海报主线解算（默认 `poster_vio → poster_independent`）与夹爪测距。

解算完成后，重点查看终端末尾的**质量概览**与 **`⚠ 建议人工抽检`** 列表。系统会自动标出 4 类可疑 take：
- 发生后端降级或局部坐标回退；
- 有效时长过短（`< 4.0s`）或明显偏离本批中位时长；
- 定位支撑缺口或海报重投影误差偏高、夹爪测距未通过；
- 夹爪全程无明显开合动作（归一化开合幅度 `< 0.25`）。

### 第 4 步：抽检可疑样本与排除废片（`umi-view.sh`）

若上一步提示存在可疑样本（或需日常抽检）：

```bash
./umi-view.sh <任务名>
```

在浏览器打开终端输出的地址，重点检查提示出的 take（对照工作镜头画面、3D 轨迹、海报平面与底部夹爪曲线）。确认为无效/废片时，点击界面中的**排除**按钮（软排除，写入批次排除清单，不会删除原片与轨迹，随时可恢复）。

### 第 5 步：导出训练数据集（`umi-export.sh`）

```bash
./umi-export.sh <任务名>                    # 单个任务导出至 datasets/<任务名>
./umi-export.sh <任务1> <任务2>             # 一次传多个任务，分别增量导出至各自目录
```

- 默认自动聚合每个 `<任务名>` 下**全部批次的所有有效非排除 take**，分别导出至 `<data_root>/datasets/<任务名>`（LeRobot `v2.1`，30 fps，`384×384`，自适应限速与夹爪二值化参数见 [`config/operations/export.yaml`](../config/operations/export.yaml)）；若传入单批次或单条 take 且省略 `--output`，终端会明确提示已自动聚合该任务全部批次（仅导单批请显式传 `--output <目录>`）；如需把多个任务合并进同一个数据集，同样显式追加 `--output <目录>`。
- 导出完成后，终端会打印任务指令汇总、夹爪连续/二值化分布诊断，以及可直接粘贴进下游 OpenPI / LeRobot 训练 YAML 的配置片段（单任务为 `data.path:`，多任务同手别为 `data.sources:`，混手别时按手别分组打印）：

```yaml
# 单任务
data:
  path: <data_root>/datasets/<任务名>
  cameras: [hand_right_color]   # 双手任务为 [hand_left_color, hand_right_color]

# 多任务批量导出
data:
  sources:
    - <data_root>/datasets/<任务1>
    - <data_root>/datasets/<任务2>
  cameras: [hand_right_color]
```

---

## 4. 场景 B：已有任务后续补采（支持一次补采多个任务，无需改 `organize.yaml`）

同一任务或多个已有任务分多天补采时，**不需要新建任务目录，也不用删旧原片，甚至不用来回修改 `organize.yaml`**：

1. 把新录制的 `.insv` 直接追加拷入对应的 `<data_root>/raw/<任务名>/`。
2. 顺序执行（单任务与多任务语法完全一致）：

```bash
# 分步执行（推荐，便于中途抽检）
./umi-organize.sh <任务1> <任务2>  # 自动继承各任务历史手别与指令，合并展示计划后只确认一次 y/N
./umi-solve.sh <任务1> <任务2>     # 自动复用历史批次结果，只解算新增批次
./umi-view.sh                      # 一次查看全部任务的抽检与异常 take
./umi-export.sh <任务1> <任务2>    # 硬链接复用历史全部已编码 MP4，分别增量更新各自数据集
```

若确认新采原片质量稳定，也可以一条命令串联归档、解算与增量导出：

```bash
./umi-organize.sh <任务1> <任务2> --export  # 统一确认一次 y/N 后自动串联 umi-solve.sh --export
```

> [!TIP]
> **下游训练提醒**：数据集增量扩充后若重新训练模型，请在训练配置中更换新的 `experiment.name`（或设为 `auto`），避免误续训旧 checkpoint 并沿用旧数据集的归一化统计量（`norm_stats`）。

---

## 5. 场景 C：剔除废片或重算单条 take

- **在查看器排除或恢复 take 后**：直接重跑 `./umi-export.sh <任务名>`。其余未变更的 episode 会直接硬链接复用既有 `.mp4` 与通道统计量，几秒内完成数据集刷新。
- **单条 take 参数调整或强制重算**：

```bash
./umi-solve.sh <任务名>/<批次>/<take> --force
./umi-export.sh <任务名>
```

重算后的 take 因清单哈希变化会自动触发该条重新编码，其余未变动 take 照常复用缓存。仅当需要忽略缓存强制全量重编码所有视频时，才显式传 `./umi-export.sh <任务名> --full`。

---

## 6. 高频命令速查卡

```bash
# 1) 新开任务：改根目录 organize.yaml 顶部 3 行（id / arm / instruction），然后：
./umi-organize.sh
./umi-solve.sh <任务>
./umi-view.sh <任务>
./umi-export.sh <任务>

# 2) 已有任务补采（单任务或多任务，不用改 organize.yaml，自动继承历史手别与指令）：
./umi-organize.sh <任务1> <任务2>           # 汇总展示所有计划后统一按一次 y/N
./umi-solve.sh <任务1> <任务2>              # 历史批次秒复用，只算新增批次
./umi-view.sh                               # 一次打开全部任务抽检与排除废片
./umi-export.sh <任务1> <任务2>             # 硬链接复用旧 MP4，分别导出至各自 datasets/<任务>

# 3) 一条命令串联（质量稳定时跳过中途手动触发）：
./umi-organize.sh <任务1> <任务2> --export  # 统一确认一次 y/N → 增量求解 → 增量导出

# 4) 单条重算 / 单批另存 / 网页处理双手漏录：
./umi-solve.sh <任务>/<批次>/<take> --force # 强制重算单条，随后重跑 ./umi-export.sh <任务>
./umi-export.sh <任务>/<批次> --output <dir> # 仅导出单批次到独立目录（不覆盖 datasets/<任务>）
# 双手漏录：将 organize.yaml 的 run.mode 改为 web → ./umi-organize.sh → 改回 auto
```

---

## 7. 常见问题速查

| 现象 | 原因与处理方式 |
|---|---|
| `umi-organize.sh` 报错“新任务与 `task.id` 不一致” | 防串台拦截：同步修改根目录 [`organize.yaml`](../organize.yaml) 的 `task.id` / `task.arm` / `task.instruction`，或在命令行补充 `--arm` 与 `--instruction`（已有任务补采会自动继承，不会触发此报错） |
| `umi-organize.sh` 报错“手别冲突” | 当前配置的 `task.arm` / `paths.kit` 与该任务已有历史批次的 `capture.arms` 不一致；核对 `organize.yaml` 或确认是否放错任务目录 |
| 终端黄字警告“检测到 N 个非当前套件相机原片” | 收件箱中有相机未在当前 `task.arm` / `paths.kit` 匹配集合中（终端已列出推荐套件名）；确认是否换了手别/未登记新相机 |
| 终端红字警告“格式不符合 X3 360 4K60” | 相机误切到 5.7K 30fps 等其他模式，已自动跳过且保留原文件；请将相机调回 360 4K60 |
| 同一次归档生成了多个批次 | 收件箱混放了多套套件或跨多天录制的原片，程序自动按「套件 + 录制日期」分批；后续直接 `./umi-solve.sh <任务名>` 一次性解算全部批次 |
| 某些 take 在 `umi-export.sh` 中未导出 | 检查该 take 是否未发布（求解失败）、被标记为已排除，或触发了局部坐标回退（`local_ok` 不会混入世界/海报坐标训练集） |
| 需要临时切换另一块数据盘 | 修改 [`config/operations/storage.yaml`](../config/operations/storage.yaml) 的 `data_root`，或单次命令前加 `UMI_DATA_ROOT=/path/to/umi_data` |
