# 独立手眼标定工具（光心 ↔ 法兰）

本目录完全独立于 `umi.*` 主代码，用于通过 **Insta360 X3 360 4K60 `.insv` + 机械臂停顿实测法兰位姿 CSV** 标定 **相机光心 ↔ 机械臂末端法兰** 之间的 6 自由度刚体变换。

## 1. 最简用法

把同一次采集得到的 **1 个 `.insv`** 和 **1 个 `.csv`** 放在同一个文件夹里，任选一种方式运行：

- **方式 A**：直接传文件夹路径（加 `--install` 可在验收通过后一键登记到设备档案，版本按相机序列号后四位命名）
  ```bash
  bash tools/hand_eye_calibration/run.sh /path/to/hand_eye_data --install
  ```
- **方式 B**：在 `tools/hand_eye_calibration/run.sh` 顶部填好 `INPUT_DIR`，然后执行
  ```bash
  bash tools/hand_eye_calibration/run.sh --install
  ```

全部可选参数（日常均可留空）：
- `--install`：验收通过（`PASS`/`WARN`）后自动登记到 `hardware/.registry/cameras/<序列号>/calibrations/flange_camera/`（版本名 `flange_camera_<后四位>_<哈希>`，`FAIL` 自动拒绝安装）；按相机–夹爪总成绑定，与套件左右手角色解耦
- `--arm left|right`：可选备注，写入 `flange_camera.json` 仅作参考，不限制套件左右手绑定
- `--output DIR`：输出目录（默认 `<数据目录>/hand_eye_out_<录像名>`）
- `--drop-poses IDS`：剔除离群姿态 `pose_id`，如 `3,15`
- `--tag-size-mm MM`：标定板单格黑框边长（默认 `24.0`）
- `--calib FILE`：显式指定相机 KB4 `calibration.json`（默认按 `.insv` 序列号查注册表）

## 2. 机械臂 CSV 格式

```csv
pose_id,timestamp_s,x_m,y_m,z_m,qx,qy,qz,qw
1,1733140001.250,0.3124,-0.1850,0.4210,0.0123,0.7012,-0.0085,0.7128
2,1733140008.610,0.3450,-0.1620,0.3650,0.1240,0.6850,-0.1120,0.7090
```

## 3. 输出产物

- `flange_camera.json`：唯一 JSON 产物，包含实测 `T_flange_camera` 与 `T_camera_flange`（`R_rows`、`t_m`、`quat_xyzw`）以及结论与完整验收指标。
  - 已知光心位姿求法兰位姿：`T_world_flange = T_world_camera @ T_camera_flange`
  - 已知法兰位姿求光心位姿：`T_world_camera = T_world_flange @ T_flange_camera`
  - 如标定时未加 `--install`，复查报告满意后也可随时补装或回滚版本：
    ```bash
    ./umi-calib.sh install /path/to/flange_camera.json
    ./umi-calib.sh devices
    ```
- `report.txt`：中文验收报告（含离群姿态自动剔除建议）。
- `overlays/pose_XXX.png`：重投影检查叠图。

## 4. 单元测试

```bash
.deps/env/bin/python -m unittest -v tools/hand_eye_calibration/test_hand_eye.py
```
