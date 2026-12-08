# 环境海报

场景处理使用环境镜头 `rear` 观测这张 ArUco 海报，根据已知角点几何估计海报相对相机的位姿。默认海报路径配置在 [`config/collection_defaults.yaml`](../../config/collection_defaults.yaml) 的 `poster.layout`（支持填**海报文件夹**、`.json` 或 `.pdf`），也可在单个批次的 `collection.yaml` 中通过 `processing.poster.layout` 覆盖。[场景配置说明](../../docs/03-场景配置与运行.md)

每个规格各自存放在独立子目录中，目录内均包含同名的 1:1 矢量打印 `.pdf` 与规范角点布局 `.json`。所有海报均采用 `DICT_4X4_100` 字典与 1 格黑边，ID 从左到右、从上到下自 `12` 起连续编号（避开夹爪指尖 `0–1`、基座 `2–3` 等预留 ID），标签朝向一致。

## 内置规格清单

| 海报文件夹 | 文件（打印 / 布局） | 适用场景 | 纸张（宽 × 高） | 网格 | 标签边长 / 间距 | 边距（左右 / 上下） | 标签数（ID） |
|---|---|---|---|---|---|---|---|
| `poster_600x900mm_6x9_tag70mm/` | [PDF](poster_600x900mm_6x9_tag70mm/poster_600x900mm_6x9_tag70mm.pdf) · [JSON](poster_600x900mm_6x9_tag70mm/poster_600x900mm_6x9_tag70mm.json) | 紧凑桌面 / 小工位 | 600 × 900 mm | 6 × 9 | 70 / 90 mm | 40 / 55 mm | 54（12–65） |
| `poster_600x900mm_6x7_tag70mm_left/` | [PDF](poster_600x900mm_6x7_tag70mm_left/poster_600x900mm_6x7_tag70mm_left.pdf) · [JSON](poster_600x900mm_6x7_tag70mm_left/poster_600x900mm_6x7_tag70mm_left.json) | 双板分体 · 左板（配对右板） | 600 × 900 mm | 6 × 7 | 70 / 90 mm | 40 / 145 mm | 42（12–53） |
| `poster_600x900mm_6x7_tag70mm_right/` | [PDF](poster_600x900mm_6x7_tag70mm_right/poster_600x900mm_6x7_tag70mm_right.pdf) · [JSON](poster_600x900mm_6x7_tag70mm_right/poster_600x900mm_6x7_tag70mm_right.json) | 双板分体 · 右板（配对左板） | 600 × 900 mm | 6 × 7 | 70 / 90 mm | 40 / 145 mm | 42（56–97） |
| `poster_800x1200mm_6x9_tag100mm/` | [PDF](poster_800x1200mm_6x9_tag100mm/poster_800x1200mm_6x9_tag100mm.pdf) · [JSON](poster_800x1200mm_6x9_tag100mm/poster_800x1200mm_6x9_tag100mm.json) | 中型台面 / 展架 | 800 × 1200 mm | 6 × 9 | 100 / 125 mm | 37.5 / 50 mm | 54（12–65） |
| `poster_1000x1500mm_7x11_tag100mm/`（默认） | [PDF](poster_1000x1500mm_7x11_tag100mm/poster_1000x1500mm_7x11_tag100mm.pdf) · [JSON](poster_1000x1500mm_7x11_tag100mm/poster_1000x1500mm_7x11_tag100mm.json) | 标准工位 | 1000 × 1500 mm | 7 × 11 | 100 / 130 mm | 60 / 50 mm | 77（12–88） |
| `poster_1500x1000mm_11x7_tag100mm/` | [PDF](poster_1500x1000mm_11x7_tag100mm/poster_1500x1000mm_11x7_tag100mm.pdf) · [JSON](poster_1500x1000mm_11x7_tag100mm/poster_1500x1000mm_11x7_tag100mm.json) | 宽幅墙面 / 横屏工位 | 1500 × 1000 mm | 11 × 7 | 100 / 130 mm | 50 / 60 mm | 77（12–88） |
| `poster_1500x2000mm_7x10_tag150mm/` | [PDF](poster_1500x2000mm_7x10_tag150mm/poster_1500x2000mm_7x10_tag150mm.pdf) · [JSON](poster_1500x2000mm_7x10_tag150mm/poster_1500x2000mm_7x10_tag150mm.json) | 大型货架 / 远距墙面 | 1500 × 2000 mm | 7 × 10 | 150 / 190 mm | 105 / 70 mm | 70（12–81） |
| `poster_2000x1200mm_11x7_tag130mm/` | [PDF](poster_2000x1200mm_11x7_tag130mm/poster_2000x1200mm_11x7_tag130mm.pdf) · [JSON](poster_2000x1200mm_11x7_tag130mm/poster_2000x1200mm_11x7_tag130mm.json) | 超宽长桌背景墙 | 2000 × 1200 mm | 11 × 7 | 130 / 165 mm | 110 / 40 mm | 77（12–88） |

如需自定义新规格，可运行生成脚本（自动建立对应子目录并同时写出 `.pdf` 与 `.json`，随后通过 `umi.perception.poster.layout.load()` 双重校核）：

```bash
.deps/env/bin/python tools/generate_poster_pdf.py \
  --width-mm 1200 --height-mm 1800 --cols 7 --rows 10 --tag-mm 120 --pitch-mm 155
```

## 布局与打印须知

布局保存每个 ID 的四个米制角点。原点是纸张左上角，X 向右、Y 向下、Z 指入纸面。角点顺序与 OpenCV 解码后的 TL/TR/BR/BL 一致。布局记录来源 PDF 的 SHA-256。所有内置规格均已通过 PDF 渲染解码与理论 JSON 角点逐一核对。

当前 `geometry_status: pdf_design` 表示已确认设计尺寸。打印时使用 **100% 实际尺寸（无缩放）**，并实测黑框边长及横纵跨标签距离。打印非等比缩放、折皱或单个标签重新粘贴会使旧几何失效。海报整体可在不同录像之间移动，各段位姿重新求解；同一段录像内保持静止、平整。

独立检测入口见[视觉模块说明](../../umi/perception/README.md)。
