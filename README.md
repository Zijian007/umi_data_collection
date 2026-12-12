# UMI 相机标定与轨迹采集

从 Insta360 X3 原始 INSV 视频生成夹爪法兰轨迹，支持浏览质检与 LeRobot 数据集增量导出。

**日常采数与导出**直接看一页式 [日常采集、处理与导出 SOP](docs/日常采集与导出SOP.md)；**首次部署**按 [快速开始与日常采集](docs/01-快速开始与日常采集.md) 完成环境安装、相机登记和套件配置。

| 命令 | 用途 |
|---|---|
| [`./umi-calib.sh`](docs/命令行参数.md#umi-calib) | 求解和验收相机标定，登记设备参数 |
| [`./umi-organize.sh`](tools/insv_organizer/README.md) | 扫描 `raw/<任务>` 原片、校验格式、去重并分批归档至 `tasks/<任务>/<批次>`（支持 `--solve --export` 一键串联） |
| [`./umi-solve.sh`](docs/命令行参数.md#umi-solve) | 重建任务轨迹、按需建图，并汇总需人工抽检的异常 take |
| [`./umi-view.sh`](docs/命令行参数.md#umi-view) | 对照原片画面查看三维轨迹、标记排除废片与查阅报告 |
| [`./umi-export.sh`](docs/命令行参数.md#umi-export) | 按任务聚合全部有效批次并增量导出为 LeRobot 数据集（支持 v2.1 / v3.0） |

## 日常流程

```bash
./umi-organize.sh                                # 归档 raw/<任务> 原片至 tasks/<任务>/<批次>
./umi-solve.sh <任务>                            # 解算轨迹并输出异常 take 抽检清单
./umi-view.sh <任务>                             # 抽检可疑轨迹、标记排除废片
./umi-export.sh <任务>                           # 全批次聚合增量导出至 datasets/<任务>（或上面加 --export）
```

全局数据根目录（派生 `raw/`、`tasks/`、`datasets/`）统一配置在 [`config/operations/storage.yaml`](config/operations/storage.yaml)。用 `hardware/kits/<套件>/kit.yaml` 配置设备与夹爪，用批次 `collection.yaml`（v2）选择使用手、后端和海报/地图设置。每次操作放在一个 `take_*` 目录中，结果从 `take_*/results/` 查看。后端选项见[场景配置与运行](docs/03-场景配置与运行.md#选择轨迹估计后端)，完整字段见[批次模板](tasks/example_task/collection.example.yaml)。

[文档导航](docs/README.md) · [命令行参考](docs/命令行参数.md) · [开发维护](docs/dev/README.md)
