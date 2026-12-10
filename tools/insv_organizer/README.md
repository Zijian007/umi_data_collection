# INSV Organizer（`umi-organize.sh`）

UMI 采集原片整理工具（位于 `tools/insv_organizer/`），负责扫描 SD 卡/收件箱里的 `.insv` 原片，自动校验 X3 360 4K60 格式、按内容哈希去重、按候选相机套件分批归档，并生成 v2 `collection.yaml` 交接给 `./umi-scene.sh`。

## 文档

- [完整使用教程](docs/使用教程.md)
- [配置参考](docs/配置参考.md)

## 快速使用

默认配置在 [`app.yaml`](app.yaml)，支持直接用命令行参数覆写（无需每次改 YAML）：

```bash
# 1. 按 config/app.yaml 默认配置运行（命令行 auto 模式）
./umi-organize.sh

# 2. 新场景一条命令直接覆写并归档（-y 跳过确认）
./umi-organize.sh \
  --inbox /mnt/sda/zijianwang/umi_data/<目录> \
  --scene <场景名> \
  --instruction "Pick up ..." \
  --kit single_right_844t,single_right_m6t5 \
  -y

# 3. 仅查看合并后的生效配置（不扫盘）
./umi-organize.sh config check --inbox ... --scene ... --kit ...

# 4. 需要人工网页整理时再开网页
./umi-organize.sh web
```

提交行为固定为“复制 → SHA-256 校验 → 原子改名”，原片保留不动；目标位置内容不同的同名文件会阻止提交。

## 常用配置项（`app.yaml`）

- `scene.id` / `scene.instruction`：场景名与任务指令。
- `paths.inbox`：原始 `.insv` 收件箱目录。
- `paths.kit`：单个套件名或候选列表（如 `[single_right_844t, single_right_m6t5]`），自动解析到本仓库 `hardware/kits/<套件>/kit.yaml`。
- `paths.output_root`：输出根目录（自动写入 `<output_root>/scenes/<场景>/<批次>`）。

## 目录结构

```text
tools/insv_organizer/
├── app.yaml           # 默认配置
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
