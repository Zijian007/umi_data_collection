# INSV Organizer（`umi-organize.sh`）

UMI 采集原片整理工具（位于 `tools/insv_organizer/`），负责扫描 `raw/<任务名>` 或 SD 卡收件箱里的 `.insv` 原片，自动校验 X3 360 4K60 格式、按内容哈希去重、按「套件 + 录制日期」分批归档至 `tasks/<任务名>/<批次>`，并生成 v3 `collection.yaml` 交接给 `./umi-solve.sh`。

## 文档

- [日常采集与导出 SOP](../../docs/日常采集与导出SOP.md)
- [命令行参数参考](../../docs/命令行参数.md#umi-organize)
- [完整使用教程](docs/使用教程.md)
- [配置参考](docs/配置参考.md)

## 快速使用

默认配置在仓库根目录 [`organize.yaml`](../../organize.yaml)，数据根目录统一继承 [`config/operations/storage.yaml`](../../config/operations/storage.yaml)，支持直接传一个或多个已有任务名补采（自动继承历史手别与指令，合并计划后只确认一次 `y/N`）：

```bash
# 1. 新任务：编辑根目录 organize.yaml 顶部 3 行（id / arm / instruction）后运行
./umi-organize.sh

# 2. 已有任务补采（支持一次传多个任务，自动继承历史 arm 与 instruction）
./umi-organize.sh <任务1> <任务2>
./umi-organize.sh /path/to/umi_data/raw/<任务名>

# 3. 归档完成后一条命令联动跑完轨迹求解与增量数据集导出
./umi-organize.sh <任务1> <任务2> --export -y

# 4. 不改 YAML 临时切到新任务并归档（防串台：切新任务须同步提供 --arm 与 --instruction）
./umi-organize.sh <新任务名或原片目录> --arm right --instruction "Pick up ..." -y

# 5. 仅查看合并后的生效配置（不扫盘）
./umi-organize.sh --show-config
```

如需人工网页手动配对/拆分批次，将根目录 `organize.yaml` 中的 `run.mode` 改为 `web` 后运行 `./umi-organize.sh`。

提交行为固定为“复制 → SHA-256 校验 → 原子改名”，源文件保留不动；目标位置内容不同的同名文件会阻止提交。

## 常用配置项（根目录 `organize.yaml`）

- `task.id` / `task.arm` / `task.instruction`：任务名、手别（`right | left | dual`，自动匹配 `hardware/kits/` 下全部同手别套件）与语言指令。
- `run.mode` / `run.confirm`：运行入口（`auto` | `web`）及命令行确认开关。
- `archive.*`：历史去重范围（`dedup_scope`）、双手按序配对阈值（`pairing`）与建图建议（`mapping`）。
- `web.*`：仅 `run.mode: web` 生效的监听地址、预览与日志配置。
- `paths.*`（可选注释区）：限定 `kit` 子集或覆写 `inbox` / `output_root` / `workspace`。

## 目录结构

```text
organize.yaml          # 仓库根目录默认配置（task / run / archive / web / paths）
tools/insv_organizer/
├── .workspace/        # 运行时缓存（hash_cache、索引、预览、日志、提交记录；git 忽略）
├── src/insv_organizer/
│   ├── cli.py         # 命令行入口（umi-organize.sh）
│   ├── configuration/ # 配置与按手别自动发现套件
│   ├── recordings/    # 扫描、格式校验、内容哈希缓存与预览
│   ├── workflow/      # 双手配对、按套件+日期分批与校验提交
│   └── web/           # 可选本地网页界面
└── tests/             # 单元与 UMI 交接契约测试
```

## 运行测试

直接通过仓库统一测试入口运行：

```bash
./test.sh --unit test_auto test_config test_core test_kit test_umi_contract
```
