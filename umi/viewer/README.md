# 查看器代码阅读指南

运行和操作见[结果查看与导出](../../docs/04-结果查看与导出.md)，启动选项见[命令行参数](../../docs/命令行参数.md#umi-view)，数据格式见[轨迹文件格式](../../docs/04-结果查看与导出.md#轨迹文件格式)。

## 阅读顺序

`server.main()` 创建 `RecordingCatalog` 并启动 HTTP 服务；`recordings.py` 负责目录发现与结果装配，`trajectory.py` 解析轨迹、逐帧约束和标签间距，`__init__.py` 定义输入错误。浏览器的 `app.mjs` 装配页面数据和图表，`library.mjs` 管理录像列表，`playback.mjs` 驱动两路视频和轨迹图表共用的任务时间轴。

## 文件职责

```text
umi/viewer/
├── __init__.py        查看器输入错误
├── __main__.py        命令入口
├── server.py          HTTP API、本地静态资源与视频 Range 流
├── recordings.py      目录发现、结果装配与双手共同时间区间
├── trajectory.py      轨迹、逐帧约束、标签间距和固定外参转换
├── video.py          限并发 FFmpeg 解码、预览与视频资源
├── cache.py          缓存身份、跨进程锁与原子发布
├── maps.py           地图校验、旧图集按需转换与缓存
├── poster_vio_viz.py poster_vio 三维海报标签、活跃观测射线与自然路标按需读取
└── static/
    app.mjs          结果加载、图表与页面装配
    library.mjs      录像列表、搜索与刷新
    playback.mjs     主时间轴、镜头切换与播放控件
    paired.mjs       第二路镜头与任务时间同步
    quality.mjs      逐帧质量与时间轴色带
    scene.mjs        三维点云、关键帧、轨迹和姿态轴、鼠标操作
    chart.mjs        速度曲线与点击定位
    media.mjs        镜头选择、两路时钟换算、预览与兼容画面请求
    math.mjs         时间定位与四元数运算
    measurements.mjs 标签间距格式化和双手时间选择
    app.css       自适应布局
```

各模块直接通过所在包导入。HTTP 入口及静态资源位置保留，结果读取不反向启动 HTTP 服务。地图转换缓存校验图集、定位记录及转换实现的文件身份。

浏览器侧自行计算三维透视投影，Canvas 显示轨迹；不从 CDN 加载绘图库。大轨迹只在绘制轮廓时降采样，逐帧读取和时间定位保留原始索引。对录像目录外的软链接不暴露文件内容，视频支持 HEAD 和单段 HTTP Range，便于拖动跳转。

配置了标签三维测距的结果，在视频下方随当前帧显示“标签中心间距 mm”，双手分别显示。后端从统一 CSV 的 `tag_distance_mm` / `tag_distance_valid` / `tag_distance_source` 读取，检查时间、有限数值和有效标志；缺失值以 JSON null 和界面“—”保留。双手共同区间裁切也同步裁切主手间距，另一手按自身时间轴取对应帧。历史结果没有这些列时隐藏该项。

测试与依赖环境见 [代码维护](../../docs/dev/README.md#验证)。Node 仅用于前端测试。

场景任务清单与轨迹结果统一由 `umi.store.task_results` 读取。

## 地图读取

共享场景任务由 `recordings.py` 适配。采集清单和 `state.json` 提供待处理、缺片及发布状态。查看器读取 `results` 或 `local_results`，校验场景版本和坐标身份，按原始时间索引裁切主手轨迹，再将另一只手的位置和四元数插值到主手时间轴。浏览器的 `paired.mjs` 跟随主时间同步第二路视频，两路视频各自使用 `video_time_offset_s`。

`trajectory.py` 一次读取场景任务 `<手>/trajectory.csv` 中的法兰位姿和夹爪测距，并使用标准库和记录的实测 `T_camera_flange` 外参重建相机、IMU 的显示轨迹。首屏 `/playback` 返回回放所需的数据，完整清单由 `/details` 提供。

`GET /api/recordings/<id>/map` 独立加载地图，不阻塞轨迹与视频。`umi.store.task_results` 从场景任务的 `results/episode.json` 读取各手指标和共享 `map` 引用。查看器校验相对路径、本场景范围、版本、坐标系与 SHA256。直接打开原位置的任务结果也使用同一份地图。

每张子地图默认最多展示 50000 点（`viewer.map_max_points` 可降低，仅抽样响应，不修改已发布地图），关键帧保留时间、位置和姿态。展示拟合不修改融合算法，残差不能解释为真实轨迹精度。环境镜头地图暂不展示。对于 `poster_vio` 任务，前端按需通过 `GET /api/recordings/<id>/poster_vio` 从 `evidence/poster_vio/` 只读加载三维海报标签网格、当前帧活跃约束射线（环境镜头→海报标签、工作镜头→跨手 `base_tag`）与保留/剔除分色自然路标点云（优先使用 `landmarks.json` 的优化后三维点，历史运行自动回退为 `numerical_inputs.npz` 的三角化初值），不影响 `published/` 结果与导出契约。

## 视频加载与缓存

首次显示通过版本化 poster URL 读取缓存首帧。已有 WebM 预览时，轨迹 API 直接返回其地址，浏览器不再先读取大 MP4。没有预览时先显示原视频或兼容画面；支持 VP8 的浏览器通过 `/preview` 启动后台生成，准备好后保持当前时间和播放状态切换。用户主动选择兼容模式时不自动切走；录像切换取消旧轮询，旧响应不能覆盖新画面。

以下均为 `config/operations/viewer.yaml` 的初始值，`--host`、`--port` 可在单次启动时覆盖。预览只读原视频，最大 720 像素宽、不放大小图，保持帧率和视野，约 1.5 Mbps，关键帧间隔 30 帧。默认最多两份编码任务并行运行、两份排队（双臂左右手同时生成预览）；生成失败保留原视频/兼容播放。首帧缓存到磁盘，最近 64 张兼容 JPEG 在内存复用，不生成整段抽帧目录。WebM 支持 Range 与版本化不可变 URL；原视频支持 ETag 重新验证。

缓存默认在 `$XDG_CACHE_HOME/umi-view`（通常为 `~/.cache/umi-view`），`UMI_VIEW_CACHE` 可指定其他目录。`maps/`、`previews/`、`posters/` 都是可再生数据，与录像目录隔离。大文件以路径、尺寸、mtime、ctime、inode 识别变更，预览编码选项及 FFmpeg 身份也进入缓存键；跨进程文件锁防重复生成，原子发布避免读取半成品。缓存可以清理，之后按需重建；不自动删除用户录像或轨迹。

默认扫描 `<data_root>/tasks/`，任务按“任务/套件/批次/take”显示。采集批次位于 `tasks/<任务>/<批次>/`，各批次独立保存 `.pipeline/maps/`；任务内部数据集中在该批次 `.pipeline/tasks/<take>/`，单独打开 take 仍可查看其结果。套件身份从 `.pipeline/manifest.yaml` 读取；自动扫描跳过 `archive/` 历史归档，直接指定归档目录仍可查看独立结果。

查看器配置、覆盖优先级和缓存失效范围见 [配置说明](../../config/README.md#运行与查看器默认值)。`--show-config` 不创建线程池、不扫描数据、不监听端口，输出逐项来源和实际缓存路径。修改配置后重启服务。
