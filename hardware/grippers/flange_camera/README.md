# 跨手单臂复用 `flange_camera` 外参（绕法兰 Z 轴旋转 180° 派生）

当前机器人左右臂末端法兰坐标系绕自身 Z 轴相差 **180°**。每台相机在 `hardware/.registry/` 中登记的是其**原手实测手眼外参**；当同一台相机在单手 kit 中跨到另一只手使用时，在对应 `kit.yaml` 的该手下显式覆盖 `gripper.flange_camera` 即可（**不要 `--install` 进注册表**，以免覆盖原手实测版本）。

## 速查表

| 相机序列号 | 原手（留空自动读注册表） | 跨手使用时在 `kit.yaml` 中显式填写 `gripper.flange_camera` |
|---|---|---|
| `IAQEB26093844T` | `left` | `right` → `../../grippers/flange_camera/IAQEB26093844T_right_from_left_rz180.json` |
| `IAQEB2607YM6T5` | `right` | `left` → `../../grippers/flange_camera/IAQEB2607YM6T5_left_from_right_rz180.json` |
| `IAQEB2609JPAR3` | `left` | `right` → `../../grippers/flange_camera/IAQEB2609JPAR3_right_from_left_rz180.json` |
| `IAQEB26097M4CP` | `right` | `left` → `../../grippers/flange_camera/IAQEB26097M4CP_left_from_right_rz180.json` |

## 示例（将原左手相机 `IAQEB26093844T` 单独作为右手）

```yaml
gripper: ../../grippers/gripper.yaml
arms:
  right:
    serial: IAQEB26093844T
    intrinsics:
      front: measured
      rear: measured
    gripper:
      flange_camera: ../../grippers/flange_camera/IAQEB26093844T_right_from_left_rz180.json
```

> 注意：当单手套件在 `arms.<hand>.gripper` 下显式覆盖 `flange_camera` 时，必须在顶层写 `gripper: ../../grippers/gripper.yaml`，否则不会自动继承共享的遮手图与夹爪测距配置。

> 换算公式：`T_camera_flange_target = T_camera_flange_source @ diag(-1, -1, 1, 1)`，`T_flange_camera_target = inv(T_camera_flange_target)`。若原手重新做过手眼标定，需同步重新派生对应文件。
