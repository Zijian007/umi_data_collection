# UMI 相机标定与轨迹采集

从 Insta360 X3 原始 INSV 视频生成夹爪 TCP 轨迹，支持浏览检查与 LeRobot 数据集导出。

**第一次采集**按[快速开始与日常采集](docs/01-快速开始与日常采集.md)完成环境安装、相机登记、套件配置和一次批次处理；已有标定与套件时可直接从[准备批次和原片](docs/01-快速开始与日常采集.md#4-准备本次配置和视频)开始。

| 命令 | 用途 |
|---|---|
| [`./umi-calib.sh`](docs/命令行参数.md#umi-calib) | 求解和验收相机标定，登记设备参数 |
| [`./umi-scene.sh`](docs/命令行参数.md#umi-scene) | 重建任务轨迹，并按需绑定或建立环境地图 |
| [`./umi-view.sh`](docs/命令行参数.md#umi-view) | 对照原片画面查看轨迹、地图和结果报告 |
| [`./umi-export.sh`](docs/命令行参数.md#umi-export) | 导出已发布的双手轨迹、视频和任务文本为 LeRobot 数据集（支持 v2.1 / v3.0） |

## 已有批次

```bash
./umi-scene.sh scenes/<场景>/<批次> --dry-run
./umi-scene.sh scenes/<场景>/<批次>
./umi-view.sh scenes/<场景>/<批次>
./umi-export.sh scenes/<场景>/<批次>          # 或在上面直接加 --export；默认值见 config/operations/export.yaml
```

用 `hardware/kits/<套件>/kit.yaml` 配置设备与夹爪，用批次 `collection.yaml`（v2）选择使用手、后端和海报/地图设置。每次操作放在一个 `take_*` 目录中，结果从 `take_*/results/` 查看。后端选项见[场景配置与运行](docs/03-场景配置与运行.md#选择轨迹估计后端)，完整字段见[批次模板](scenes/example_scene/collection.example.yaml)。

[文档导航](docs/README.md) · [命令行参考](docs/命令行参数.md) · [开发维护](docs/dev/README.md)
