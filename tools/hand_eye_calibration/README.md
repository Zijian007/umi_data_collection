# 独立手眼标定工具（光心 ↔ 法兰）

本目录完全独立于 `umi.*` 主代码，也不读取或依赖 `tcp_camera.json`，仅通过 **Insta360 X3 360 4K60 `.insv` 视频 + 机械臂停顿实测法兰位姿 CSV** 标定 **相机光心 ↔ 机械臂末端法兰** 之间的 6 自由度刚体变换。

## 1. 输入准备

1. **`.insv` 原始录像**：X3 360 4K60 模式连续录制。
2. **机械臂位姿 CSV**：表头与字段如下（四元数为 `xyzw`、单位为米，读取真机实测法兰位姿）：
   ```csv
   pose_id,timestamp_s,x_m,y_m,z_m,qx,qy,qz,qw
   1,1733140001.250,0.3124,-0.1850,0.4210,0.0123,0.7012,-0.0085,0.7128
   2,1733140008.610,0.3450,-0.1620,0.3650,0.1240,0.6850,-0.1120,0.7090
   ```
3. **标定板**：默认使用 X3 标定用的 AprilGrid 标定板（`hardware/calibration_targets/aprilgrid.json`，默认黑框边长 `24.0 mm`）。
4. **相机 KB4 内参**：默认自动按 `.insv` 中的相机序列号从 `hardware/.registry` 查找已安装的 `front` 实测标定；也可用 `CALIB_JSON` / `--calib` 显式指定任意 Basalt `calibration.json`。

## 2. 运行方式

**方式 A（推荐）：直接在 `run.sh` 顶部给变量赋值后运行**
打开 `tools/hand_eye_calibration/run.sh`，填写 `INSV_PATH`、`POSES_CSV`、`OUTPUT_DIR`（`TAG_SIZE_MM` 已默认 `24.0`），然后执行：
```bash
bash tools/hand_eye_calibration/run.sh
```

**方式 B：命令行传参（会覆盖 `run.sh` 中的同名预设）**
```bash
bash tools/hand_eye_calibration/run.sh \
  --insv /path/to/recording.insv \
  --poses-csv /path/to/flange_poses.csv \
  --output /tmp/hand_eye_out
```

## 3. 输出产物（写入 `--output` 目录）

- `flange_camera.json`：实测标定结果，同时提供 `T_flange_camera`（光心在法兰系下）和 `T_camera_flange`（法兰在光心系下），均包含 `R_rows`、`t_m`、`quat_xyzw`、`euler_xyz_deg`、`matrix_4x4`。
- `report.txt`：中文验收报告（`PASS`/`WARN`/`FAIL`、4 种 $AX=XB$ 算法一致性、全角点 KB4 重投影 RMSE、留出法验证与逐姿态误差表）。
- `hand_eye_result.json`：完整结构化审计结果。
- `overlays/pose_XXX.png`：重投影叠图（绿圈=观测角点，红叉=重投影角点，黄线=10 倍放大残差）。

## 4. 运行自带单元测试

```bash
.deps/env/bin/python -m unittest -v tools/hand_eye_calibration/test_hand_eye.py
```
