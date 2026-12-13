# UMI 相机标定与轨迹采集

从 Insta360 X3 原始 INSV 视频生成夹爪法兰轨迹，支持浏览质检与 LeRobot 数据集增量导出。

**日常采数与导出**直接看一页式 [日常采集、处理与导出 SOP](docs/日常采集与导出SOP.md)；**首次部署**按 [快速开始与日常采集](docs/01-快速开始与日常采集.md) 完成环境安装、相机登记和套件配置。

| 命令 | 用途 |
|---|---|
| [`./umi-calib.sh`](docs/命令行参数.md#umi-calib) | 求解和验收相机标定，登记设备参数 |
| [`./umi-organize.sh`](docs/命令行参数.md#umi-organize) | 扫描 `raw/<任务>` 原片、校验 4K60、去重并按「套件 + 日期」分批归档至 `tasks/<任务>/<批次>`（支持多任务自动继承与 `--solve`/`--export` 串联） |
| [`./umi-solve.sh`](docs/命令行参数.md#umi-solve) | 重建任务轨迹、按需建图，并汇总需人工抽检的异常 `take` |
| [`./umi-view.sh`](docs/命令行参数.md#umi-view) | 对照原片画面查看三维轨迹、标记排除废片与查阅报告 |
| [`./umi-export.sh`](docs/命令行参数.md#umi-export) | 按任务聚合全部有效批次并增量导出为 LeRobot 数据集（支持一次批量导出多个任务） |
| [`./umi-app.sh`](tools/umi_app/README.md) | 本地 Web 工作台：任务总览、归档预览、求解/导出后台作业队列与内嵌 3D 抽检（与以上命令完全互通） |

## 日常流程

核心心智模型：**`task`（任务名）贯穿全流程**——原片放 `raw/<任务>`，归档与求解在 `tasks/<任务>/<自动批次>`，导出在 `datasets/<任务>`；新任务只需在根目录 [`organize.yaml`](organize.yaml) 填 `id / arm / instruction` 3 行（`arm: right|left|dual` 自动匹配该手别全部相机套件），已有任务补采直接传任务名即可自动继承：

```bash
# 新任务（编辑 organize.yaml 顶部 3 行后）
./umi-organize.sh                                # 归档 raw/<任务> 至 tasks/<任务>/<批次>
./umi-solve.sh <任务>                            # 增量求解轨迹并输出异常 take 抽检清单
./umi-view.sh <任务>                             # 抽检可疑轨迹、一键软排除废片
./umi-export.sh <任务>                           # 全批次聚合增量导出至 datasets/<任务>

# 已有任务补采（单/多任务均不用改 organize.yaml，4 个命令统一传任务名）
./umi-organize.sh <任务1> <任务2>                # 自动继承历史手别与指令，统一确认一次 y/N
./umi-solve.sh <任务1> <任务2>                   # 历史批次自动复用，仅求解新增批次
./umi-export.sh <任务1> <任务2>                  # 分别增量导出至各自 datasets/<任务>

# 或者全程在浏览器里操作（默认 http://127.0.0.1:9090，远程用 ssh -L 9090:127.0.0.1:9090 <服务器>）
./umi-app.sh
```

全局数据根目录（派生 `raw/`、`tasks/`、`datasets/`）统一配置在 [`config/operations/storage.yaml`](config/operations/storage.yaml)。用 `hardware/kits/<套件>/kit.yaml` 维护设备与夹爪绑定，用批次 `collection.yaml`（v3，对应地图计划 `.pipeline/map_epochs.yaml` 为 v2）覆盖后端与海报/地图设置。后端选项见[场景配置与运行](docs/03-场景配置与运行.md#选择轨迹估计后端)，完整字段见[批次模板](tasks/example_task/collection.example.yaml)。

[文档导航](docs/README.md) · [命令行参考](docs/命令行参数.md) · [Organizer 详细文档](tools/insv_organizer/README.md) · [开发维护](docs/dev/README.md)
