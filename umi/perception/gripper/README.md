# 夹爪测量

三维中心距从 `distance.measure_tag_distances()` 进入。它为输出时刻匹配原片曝光，计算两枚标签的三维中心，随后补检和验收。

```text
umi/perception/gripper/
├── __init__.py
├── distance.py     # 边长读取、KB4 测距、几何缓存与验收
├── detection.py    # 单帧 ROI、标签角点、重复 ID 与歧义
├── sampling.py     # 最近真实 PTS、补检取帧与检测缓存
└── recovery.py     # 常规补检、长缺口复核、短缺口增强
```

场景启用环境海报时通过 `distance.prepare_scan()` 与海报共用解码注册检测；测量步骤使用 `detection.FrameDetector` 裁剪 ROI、转换灰度并恢复角点坐标。

双向和短缺口复核接收已对齐的图像和角点状态。`sampling.py` 负责匹配曝光、取灰度 ROI 和读写复核缓存。

## 夹爪标签中心三维间距

`distance.py` 计算 KB4 标签位姿和三维中心距离，并负责几何缓存和验收。测量从夹爪标签 ID 0/1 的原始四角点、工作镜头 KB4 内参及各自标签边长，求两枚夹爪标签中心在相机坐标系中的位置，输出其三维欧氏距离（mm）。

套件配置 `gripper.tag_distance: tag_distance.json`，文件须显式包含 `{"tag_sizes_mm":{"0":13.0,"1":13.0},"closed_mm":35.0,"open_mm":96.0}`；两枚边长与物理量程端点 `0 < closed_mm < open_mm` 必须为正数（重建阶段据此直接将毫米中心距归一化为 `[0.0, 1.0]` 闭合度 `gripper_closure` 写入 `trajectory.csv`，`0.0` 全开、`1.0` 全闭）。测量黑色外框，不含白边；尺寸变化线性改变尺度，不能借用标定板尺寸。标签中心距按最终轨迹时间点检测并缓存 `[帧, ID, 角点, xy]`，重复/缺失 ID 的角点保留 NaN。改尺寸或内参会复用角点重算几何，有效比例不足时再补检尚未尝试的帧。

场景测距默认使用 `config/algorithms/reconstruction/common.yaml` 的 `gripper_tags.roi_px`，初始值为 `LEFT TOP RIGHT BOTTOM = 0 920 1920 1360`，原点在 1920×1920 工作镜头半幅左上角，可在专家配置中覆盖。检测先裁剪源像素平面，再将 ROI 转灰度，最终恢复原始半幅坐标。`video.crop_*` 用于轨迹视频准备。

共享灰度转换保留颜色空间、亮度量程及色度采样对齐；奇数 ROI 坐标先对齐后取回精确边界，高位深转 8 位保留抖动相位。视频仍需解码源帧，减少的是灰度转换和检测的像素量。

场景同时启用环境海报和中心距时，首次扫描通过 `umi/perception/video/decode.py` 共用一次顺序解码，检测和缓存仍分别维护；缓存全部命中时不解码。中心距的有界补检仍按需从关键帧开始，不改变补检顺序或验收门限。

三维计算直接使用 1920×1920 标定全半幅坐标与对应 KB4 内参；不使用 720 播放视频内参直接解释原片角点。超出有效鱼眼视场（r ≤ 880 px）或前向 85° 射线范围、退化/过小四边形、无正深度解、重投影误差超限的观测保持缺失。使用 IPPE_SQUARE 两解并按鱼眼重投影误差选择；两解误差相差不超过 0.25 px、中心差超过配置门限时保留 `ambiguous_pose`。

质量参数在 `reconstruction/common.yaml` 的 `gripper_tags`：`maximum_reprojection_error_px` 默认 2.0（每角点二维残差的 RMS），`maximum_center_ambiguity_mm` 默认 2.0；用 `--expert-config` 按同一字段路径覆盖。原片测量按最近的实际帧对齐轨迹时钟，限制在半个源帧周期内；不补缺口或用前帧值代替当前缺失。当同录像已有足够双标签观测（≥ 10 帧）且对称滑轨拟合自检 RMSE ≤ 2.0 mm 时，单侧标签被遮挡但另一侧通过 KB4 PnP 及滑轨法向残差检查的帧，自动由对称中点与滑轨方向推算中心距并标记为 `single_tag_0` 或 `single_tag_1`。`trajectory.csv` 增加 `tag_distance_mm`、`tag_distance_valid`、`tag_distance_source`、`gripper_closure`，无效数值留空；有效来源为 `two_tags`、`single_tag_0`、`single_tag_1`，无效来源包括 `missing`、`outside_calibration`、`invalid_geometry`、`pose_failed`、`high_reprojection_error`、`ambiguous_pose`、`ambiguous_detection`、`unmatched_time`。

`gripper_tags.verified_gap_recovery` 在场景处理中默认开启。长缺口从两端跟踪标签，也在每帧做局部对比度增强解码。增强候选先对照原图黑框精化角点，再用原帧验码和 KB4 几何检查复核；模板跟踪复核同样支持亮度梯度补偿读码，当同帧仅缺单枚标签时可与原片已检出的另一枚标签互补并通过几何及逐格读码复核。多个候选的对应角点差异超过 1.5 个原始像素时保留歧义标记。模板候选也要求两个方向的角点一致。系统还会用 `recovery_batch_size` 限制每手短缺口的额外补检数，优先处理已找到两枚标签的帧。报告在 `detection.verified_gap_recovery` 和 `detection.short_gap_recovery` 记录接受帧、冲突和缓存键。

`TagDistanceRequest` 将原片、尺寸、相机、哈希、`TagPoseQuality`、ROI 和验收要求组合为具名输入。`sampling.py` 按真实 PTS 为每个最终轨迹帧选择最近源帧，裁剪到配置 ROI 后检测，不缩小检测像素；解码仍读取压缩视频，非输出时间点不执行标签检测。超出源时钟范围或帧间隔过大时保持 `unmatched_time`。3D 测距主检测使用极性敏感的 `CORNER_REFINE_APRILTAG` 以精确锁定 6 mm 黑框内缘，缺漏标签再由 ArUco 轮廓与向内黑框极性精修补全，避免细白贴纸外缘造成重投影超限或尺度偏小。

先用快速模式扫描全段全部输出帧并完成三维检查。每只手同时满足两项才通过：有效帧数（`two_tags` 及通过对称自检的 `single_tag_0` / `single_tag_1`）除以最终 CSV 总帧数达到 `gripper_tags.minimum_valid_fraction`（默认 0.5，范围 `(0, 1]`），且连续没有有效三维中心距的帧数不超过 `gripper_tags.maximum_missing_frames`（默认 45，非负整数，0 表示不允许缺失）。恰好等于上限通过；开头、结尾、所有无效原因都计入连续缺失。该上限按最终输出帧计数，默认约 60 帧/秒（`video.frame_step: 1`）时 45 帧约为 0.75 秒（30 帧/秒时约为 1.5 秒）；调整输出频率后帧数上限不自动改变。

两项中任一不满足就执行有界补检，优先处理最长超限缺口中间的小窗口；只需提高总比例时，优先已有标签的帧并分散补检时间点。根据全段已识别标签学习 ROI 内的活动子区域，每 30 个输出帧中的固定时间点重新搜索整个配置 ROI。每帧最多放大补检 16 个候选，保留 2 倍、3 倍和锐化 3 倍尝试；总比例已通过但仍有长缺口时继续补检，两项同时达标才停止。若已有连续超过上限的帧完成补检后仍无效，或已知重复 ID/源时间缺失使其无法恢复，其他帧不能桥接这段缺口，提前以 `unrecoverable_gap` 失败，不再尝试无关帧。补检解码从目标前的关键帧开始，保留邻帧做最近 PTS 匹配。快速扫描已得到的其余有效帧全部保留，重复 ID 或两轮识别冲突不会通过补检变成有效测量。

快速角点与补检角点保存在批次 `.pipeline/tasks/<任务>/cache/sampled_tags/`。角点身份包含原片、输出时间点、ROI 和检测设置。几何缓存绑定角点内容与当前测量。收紧覆盖要求时复用已有角点，继续补检尚未尝试的帧。双向补检遇到反光时用局部对比度增强来定位，再根据原帧黑边消除亮度梯度，并逐格校验编码。覆盖验收与轨迹验收分别记录；`episode.json` 保存各手的测距比例、门限、超限缺口帧号和原片时间，CSV 保留缺失标记。配置了 `gripper.tag_distance` 的手会执行这项验收。

夹爪检测和测距共用 `umi/infra/cache.py` 的 NPZ 缓存读写。裁剪后的任务先查自己的快速角点缓存，首次缺失时才从完整时间轴的检测结果复制对应帧。补检跟踪当前有效帧、仍可补检的帧和超限缺口，停下后生成完整验收报告。

`umi-scene.sh run` 默认把 OpenCV 限为 4 个线程，避免小区域检测启用整机全部 CPU 线程；可用环境变量 `UMI_OPENCV_THREADS` 覆盖（正整数）。

`episode.json` 的 `tag_distance.<手>` 唯一保存尺寸、内参、检测设置、有效比例和拒绝原因数量。`umi-view` 同步显示当前帧间距，双手分别显示。重投影与双解检查是内部质量检查，实际毫米精度仍需独立测量核验。配置和轨迹输出字段见[夹爪标签三维中心距](../../../docs/05-任务同步与夹爪测量.md#3-夹爪标签三维中心距)。
