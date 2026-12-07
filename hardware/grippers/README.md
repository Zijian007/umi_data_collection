# 夹爪硬件资产

本目录统一存放跨套件复用的夹爪硬件资产与默认配置：

```text
hardware/grippers/
├── gripper.yaml                 # 默认共享夹爪配置：mask、指尖测距标签、基座 base_tag
└── masks/
    └── front_hand_mask.png      # 工作镜头通用遮手图（1920×1920 灰度 PNG，非零像素为遮挡）
```

- **多 kit 按相机序列号托管手眼外参（推荐）**：完成手眼标定后可直接运行 `./umi-calib.sh install <flange_camera.json>` 将该相机的法兰外参登记到 `hardware/.registry/cameras/<序列号>/calibrations/flange_camera/`。解析优先级为：`kit.yaml` 单手显式覆盖 → `.registry` 按相机序列号自动绑定（并校验 `arm` 一致防串手）→ `hardware/grippers/gripper.yaml` 默认回退。
- **所有套件默认继承 `hardware/grippers/gripper.yaml`**，因此在 `hardware/kits/<套件>/kit.yaml` 中通常只需写左右手相机 `serial` 与镜头 `intrinsics` 来源，无需重复填写夹爪路径或贴纸尺寸。
- **单套件或单手特例**：可在 `kit.yaml` 顶层写 `gripper: ../../grippers/<型号>/gripper.yaml` 切换整套夹爪配置，或在对应手的 `arms.<side>.gripper` 下局部覆盖任意字段（如仅改 `base_tag.size_mm`、`mask` 或设某可选项为 `null` 关闭）。
- **重画 1920×1920 遮手图**：可先从原片截取工作镜头半幅作为底图，覆盖夹爪最大张开与闭合的整个行程并留 15–25 px 余量涂白，同时保留 `r > 880 px` 鱼眼黑边遮罩：
  ```bash
  ffmpeg -ss 5 -i 你的录像.insv -vf "crop=1920:1920:1920:0" -frames:v 1 front_1920.png
  ```
- 运行入口会把实际解析的资产复制到批次/任务快照并记录哈希，保证历史结果可追溯。
