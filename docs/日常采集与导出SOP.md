# 日常采集、处理与导出 SOP

面向已完成首次环境安装、相机标定与套件配置的日常采数与训练流程（首次搭建见[快速开始与日常采集](01-快速开始与日常采集.md)）。以下命令均在仓库根目录执行。

[文档导航](README.md) · [命令行参数参考](命令行参数.md) · [场景配置与排障](03-场景配置与运行.md) · [结果查看与导出](04-结果查看与导出.md)

---

## 1. 统一目录布局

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

---

## 3. 场景 A：新开一个采集任务

### 第 1 步：拷贝原片到 `raw/<任务名>/`

将 Insta360 X3 录制的原始 `.insv`（**360 视频 4K60** 模式，保留原始文件名，勿经 Studio 剪辑或转码）直接放入：

```text
<data_root>/raw/<任务名>/
```

### 第 2 步：配置任务并归档（`umi-organize.sh`）

编辑仓库根目录 [`organize.yaml`](../organize.yaml)，同步更新 `task.id`、`task.instruction`（以及按需更新候选套件 `paths.kit`）：

```yaml
task:
  id: 20261210_new_task_right
  instruction: Pick up the object and place it into the basket.

paths:
  kit: [single_right_844t, single_right_m6t5]
```

运行归档：

```bash
./umi-organize.sh
```

- **自动定位目录**：无参数运行时自动扫描 `<data_root>/raw/<task.id>`，归档到 `<data_root>/tasks/<task.id>/<YYYYMMDD_NNN>/`；也支持直接传任务名或原片目录（如 `./umi-organize.sh <任务名>` 或 `./umi-organize.sh <data_root>/raw/<任务名>`）。
- **防串台校验**：若传入的新任务名或原片目录名与 `organize.yaml` 的 `task.id` 不一致且未提供 `--instruction`，程序会直接拦截退出，防止旧任务的语言指令污染新原片（临时单次运行可补 `--instruction "<新指令>"`）。
- **自动过滤与分批**：自动按内容哈希跳过已归档原片与重复副本，自动跳过非 4K60 误录文件并红字提示，多套件原片自动拆为独立批次。核对终端计划并输入 `y` 确认提交（源文件保留不删除）。

### 第 3 步：轨迹解算与异常初筛（`umi-solve.sh`）

```bash
./umi-solve.sh <任务名>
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

- 默认自动聚合每个 `<任务名>` 下**全部批次的所有有效非排除 take**，分别导出至 `<data_root>/datasets/<任务名>`（LeRobot `v2.1`，30 fps，`384×384`，自适应限速与夹爪二值化参数见 [`config/operations/export.yaml`](../config/operations/export.yaml)）；如需把多个任务合并进同一个数据集，显式追加 `--output <目录>`。
- 导出完成后，终端会打印任务指令汇总、夹爪连续/二值化分布诊断，以及可直接粘贴进下游 OpenPI / LeRobot 训练 YAML 的配置片段：

```yaml
data:
  path: <data_root>/datasets/<任务名>
  cameras: [hand_right_color]   # 双手任务为 [hand_left_color, hand_right_color]
```

---

## 4. 场景 B：同一任务后续补采（增量更新）

同一任务分多天或多轮补采时，**不需要新建任务目录，也不用删旧原片**：

1. 把新录制的 `.insv` 直接追加拷入同一个 `<data_root>/raw/<任务名>/`。
2. 顺序执行（或直接用一键串联）：

```bash
# 分步执行（推荐，便于中途抽检）
./umi-organize.sh                # 命中持久化哈希缓存秒跳旧片，仅将新片归档为新批次
./umi-solve.sh <任务名>          # 自动复用历史批次结果，只解算新增批次
./umi-view.sh <任务名>           # 按需抽检新批次的可疑 take
./umi-export.sh <任务名>         # 硬链接复用历史全部已编码 MP4，仅编码新增 episode
```

若确认新采原片质量稳定，也可以一条命令串联归档、解算与增量导出：

```bash
./umi-organize.sh --export       # 归档确认后自动串联 umi-solve.sh --export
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

## 6. 常见问题速查

| 现象 | 原因与处理方式 |
|---|---|
| `umi-organize.sh` 报错“扫描目录名/目标任务与 `task.id` 不一致” | 防串台拦截：同步修改根目录 [`organize.yaml`](../organize.yaml) 的 `task.id` 和 `task.instruction`，或在命令行补充 `--instruction "<新指令>"` |
| 终端红字警告“格式不符合 X3 360 4K60” | 相机误切到 5.7K 30fps 等其他模式，已自动跳过且保留原文件；请将相机调回 360 4K60 |
| 同一次归档生成了多个批次 | 同一收件箱混放了多套套件（如不同序列号相机）的原片，程序按套件自动分批；后续直接 `./umi-solve.sh <任务名>` 一次性解算全部批次 |
| 某些 take 在 `umi-export.sh` 中未导出 | 检查该 take 是否未发布（求解失败）、被标记为已排除，或触发了局部坐标回退（`local_ok` 不会混入世界/海报坐标训练集） |
| 需要临时切换另一块数据盘 | 修改 [`config/operations/storage.yaml`](../config/operations/storage.yaml) 的 `data_root`，或单次命令前加 `UMI_DATA_ROOT=/path/to/umi_data` |
