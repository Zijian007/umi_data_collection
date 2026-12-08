# 感知与视觉执行

`video/recording.py` 读取原片时间戳和 IMU，`video/hwaccel.py` 负责 NVIDIA 硬编解码（`h264_cuvid` / `h264_nvenc`）探测、直接 Y 平面灰度提取与软解回退，`video/lens.py` 准备标定设置、遮手图和镜头视频（硬件就绪时支持全 GPU 裁切缩放编码），`video/decode.py` 向多个检测器交付同一批原始帧。

`orb/slam.py` 接收镜头视频与 `OrbContext`，执行建图和固定地图定位。`orb/merge.py` 合并逐图定位，`orb/atlas.py` 读取图集并准备展示几何。`orb/settings.py` 将标定与镜头几何转换为 ORB 配置。引擎路径与能力由 `umi/perception/orb/install.py` 提供，通用进程日志与取消在 `umi/infra/execution.py`。镜头准备只使用所选镜头的设置文本、裁切和遮手图。建图和定位的调用方在运行时提供引擎。

`poster/` 按布局提取并验证角点，提供投影、PnP 和质量诊断。`gripper/` 提供夹爪标签检测与三维中心距，`audio/` 估计录像时钟偏移，`audio/media.py` 提供两种算法共用的媒体读取。场景和逐段引擎使用这些观测选择定位流程并处理 IMU 融合。

环境海报角点由 `poster.detection.cached()` 提供，布局默认使用已核对 PDF 的 [77 标签布局](../../hardware/environment_poster/poster_1000x1500mm_7x11_tag100mm/poster_1000x1500mm_7x11_tag100mm.json)。

仅接受 X3 3840×1920、约 59.94 fps 的双镜头原片，检测左半幅 `rear`。字典为 `DICT_4X4_100`，默认登记 ID 12–88、黑边 1 格；按字典检查各格灰度判别裕量，通过筛选后同帧重复 ID 全部拒绝，其他 ID 计为未知。默认每两个源帧取一个，保存真实 PTS。调用方通过 `DetectionSettings` 指定采样步长与最短投影边长，黑边格数来自布局。

输出 `observations.npz`（采样源帧号、视频时刻、ID、原始半幅角点及筛选标记）、`detection.json`（原片和检测设置及角点文件哈希）和 `report.json`。`TagObservations.corners_px` 直接对应 1920×1920 标定半幅坐标（零裁切边距），`imu_times_s(offset)` 显式接收环境镜头时间偏移；默认观测只含视频时间。`in_calibrated_crop` 表示四角均在半幅有效圆形视场内，默认半径 880 px。视场外的检测保留用于统计，`usable=False`。

`poster.detection.load_observations(path)` 是原始角点 NPZ 的统一读取入口：禁用 pickle，恢复全部数组并验证时间、索引、角点与有效性契约。检测缓存、建图快照、场景融合和独立引擎共用该入口；来源身份与哈希仍由各自调用方核对。

可见率按采样帧计算，同一帧多个 ID 不重复计为多个时刻；最长缺口也是采样统计，不能推断跳过的帧。`usable` 仅表示最短投影边长与圆形视场筛选通过，不是海报位姿可观测性或轨迹验收。报告记录当前布局和 PDF 来源哈希，角点缓存与物理几何分开；更正尺寸时可复用像素观测。布局是 `pdf_design`，不代表已测量打印成品。场景的海报布局、裁剪和融合开关见[后端配置](../../docs/03-场景配置与运行.md#选择轨迹估计后端)。

`VideoDecode` 向采样中心距和环境海报检测器交付同一原始帧，各自保留 ROI、采样规则和检测状态。场景同时启用海报与中心距检测时预先填充各自缓存；缓存命中的检测器不注册，全部命中时不打开视频。中心距按最近真实 PTS 选择输出帧，海报按源帧号采样。各检测器按原片和自身设置独立判断角点缓存是否可复用；检测器专用参数变化只重跑受影响的检测。ffmpeg 镜头视频生成与按需补检仍单独解码。

视频参数来自父流程已解析的 `video` 参数，字段说明见[视频处理参数](../../config/README.md#视频处理参数)。`prepare()` 将 `frame_step` 传给时间戳提取；`prepare_lens_videos()` 直接调用 `render()` 并沿用父流程参数，不再写临时参数文件或二次解析配置。裁切范围、内参、遮手图与 SLAM 帧率按同一配置生成，注册表中的原始测量资产保持只读。

`build_maps()` 允许更新地图并保存图集；`localize_map()` 加载固定图集，使用 `localization_only`，不扩建地图。二者共用底层可执行文件，分次调用。

`localize_map(..., reverse=True)` 使用引擎的 `--reverse`，按约 64 MiB 的帧块逆序解码，不生成中间视频。CSV 按逆序写原始帧号和原始视频时间，视觉引擎内部使用递增时间；只允许加载固定地图的定位，不允许反向建图或导出建图轨迹。场景层负责排序、转换到相机–IMU 时间并复核两方向位姿。仅开头缺失时，短窗倒放未补齐会尝试 `--reverse --warm_reverse`。引擎从原片起点正向跟踪到折返点，再保留同一跟踪器状态回读；反向 CSV 排除折返点，只记录回读的帧。能力字段为 `warm_reverse_localization`，旧驱动仍可使用普通倒放。旧安装需要重编译 `x3_mono_slam`；`--capabilities` 的 `reverse_localization` 表明已支持。

`frame_range=(start, end)` 可限制原始帧区间 `[start, end)`；运行验收按区间长度检查结束统计，CSV 必须保留绝对帧号。场景优先反向重放缺口及上下文；未完全补齐时回退整段反向，建图和逐图尺度求解继续使用全片。

每次 ORB 执行写 `execution.json`，包含退出码、预期帧数和验收结论。正常结束也需要完整的帧索引、有限时间、有效定位姿态及结束统计。历史引擎在 Shutdown/析构阶段的 SIGSEGV（139/-11）仅在这些完整性检查通过后允许进入后续地图/定位产物检查。超时、强制终止及其他退出码不接受。此兼容策略保留了历史运行能力，不把异常退出等同于正常结束。

`logs/tracking.json` 记录各镜头各阶段的覆盖统计；文本日志供排障，结构化记录供结果生成。独立重建另写 `logs/run.json` 记录运行身份和完成状态。

第三方仍安装在其原有 `Examples/Monocular-Inertial` 路径，实际使用纯视觉模式，Python 代码通过 `umi/perception/orb/install.py` 访问。当前构建默认启用修复后的前向 KB4，限制单射线角度 ≤85°，不支持完整 >180° 视野。`umi.perception.orb.install.require_forward_kb4()` 检查实际二进制的 `--capabilities`；工厂来源遇到旧引擎时明确报错，需要重编译。实测与工厂来源共用同一几何，重编引擎后用 `umi-scene.sh run --force` 重建地图。
