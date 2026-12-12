# INSV Organizer（`umi-organize.sh`）

UMI 采集原片整理工具（位于 `tools/insv_organizer/`），负责扫描 `raw/<任务名>` 或 SD 卡收件箱里的 `.insv` 原片，自动校验 X3 360 4K60 格式、按内容哈希去重、按候选相机套件分批归档至 `tasks/<任务名>/<批次>`，并生成 v2 `collection.yaml` 交接给 `./umi-solve.sh`。

## 文档

- [完整使用教程](docs/使用教程.md)
- [配置参考](docs/配置参考.md)

## 快速使用

默认配置在仓库根目录 [`organize.yaml`](../../organize.yaml)，数据根目录统一继承 [`config/operations/storage.yaml`](../../config/operations/storage.yaml)，并支持直接传任务名/原片目录或联动定位与导出：

```bash
# 1. 按根目录 organize.yaml 默认配置运行
./umi-organize.sh

# 2. 直接传任务名或原片目录（与其他脚本风格统一）
./umi-organize.sh <任务名>
./umi-organize.sh /path/to/umi_data/raw/<任务名>

# 3. 归档完成后一条命令联动跑完轨迹求解与增量数据集导出
./umi-organize.sh --solve --export -y

# 4. 不改 YAML 临时切到新任务并归档（防串台：切新任务须同步提供 --instruction）
./umi-organize.sh <新任务名或原片目录> --instruction "Pick up ..." --kit single_right_844t,single_right_m6t5 -y

# 5. 仅查看合并后的生效配置（不扫盘）
./umi-organize.sh --show-config
```

如需人工网页手动配对/拆分批次，在根目录 `organize.yaml` 中开启 `run: { web: { enabled: true } }` 后运行 `./umi-organize.sh`。

提交行为固定为“复制 → SHA-256 校验 → 原子改名”，源文件保留不动；目标位置内容不同的同名文件会阻止提交。

## 常用配置项（根目录 `organize.yaml`）

- `task.id` / `task.instruction`：任务名与语言指令（`paths.inbox` 省略时自动扫描 `<data_root>/raw/<task.id>`）。
- `paths.kit`：单个套件名或候选列表（如 `[single_right_844t, single_right_m6t5]`），自动解析到本仓库 `hardware/kits/<套件>/kit.yaml`。
- `paths.inbox` / `paths.output_root`：可选覆写（省略时继承 `config/operations/storage.yaml` 的 `data_root`，归档至 `<output_root>/tasks/<任务>/<批次>`）。
- `run.web.enabled`：默认 `false`（走命令行自动归档）；设为 `true` 时启动本地网页界面。

## 目录结构

```text
organize.yaml          # 仓库根目录默认配置（task + kit）
tools/insv_organizer/
├── .workspace/        # 运行时缓存（hash_cache、索引、预览、日志、提交记录；git 忽略）
├── src/insv_organizer/
│   ├── cli.py         # 命令行入口（umi-organize.sh）
│   ├── configuration/ # 配置与 kit 绑定
│   ├── recordings/    # 扫描、格式校验、内容哈希缓存与预览
│   ├── workflow/      # 双手配对、分批编排与校验提交
│   └── web/           # 可选本地网页界面
└── tests/             # 单元与 UMI 交接契约测试
```

## 运行测试

直接通过仓库统一测试入口运行：

```bash
./test.sh --unit test_auto test_config test_core test_kit test_umi_contract
```
