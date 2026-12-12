# 任务批次目录

每次采集归档到 `tasks/<任务>/<批次>/`。日常使用 `./umi-organize.sh` 自动生成批次与 `collection.yaml`；手工准备时可从[批次模板](example_task/collection.example.yaml)复制一份 `collection.yaml`，再按[批次准备指南](../docs/01-快速开始与日常采集.md#4-准备本次配置和视频)放置原片。

- `mapping/` 仅在使用固定场景地图（`scene_map`）时保存建图原片。
- `take_*/left/` 和 `take_*/right/` 保存已分组任务的原片，`pending/` 保存待配对原片。
- `take_*/results/` 是成功结果入口，`.pipeline/` 由程序管理。

运行 `./umi-solve.sh <任务>` 或 `./umi-solve.sh tasks/<任务>/<批次>`。后端、地图复用、补片和排障见[场景配置与运行](../docs/03-场景配置与运行.md)。
