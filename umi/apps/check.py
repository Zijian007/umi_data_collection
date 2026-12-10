"""环境与设备健康自检，供 install.sh 与 test.sh --checks 调用。"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess

from umi.calibration import devices as inventory
from umi.devices import camera_selection as trajectory_calibration
from umi.infra.paths import ORB_SETTINGS_ROOT, PROJECT_ROOT
from umi.infra.terminal import Console
from umi.perception.orb.install import orb_child_environment, orb_directory, orb_executable, orb_vocabulary

console = Console("轨迹")


def check() -> int:
    """检查重建运行时依赖、本地工具与设备标定。"""
    ok = True

    def line(good: bool, what: str, detail: str = "") -> None:
        nonlocal ok
        ok &= good
        console.write(what + (f"；{detail}" if detail else ""), state="正常" if good else "缺失")

    console.write("环境检查")
    for module_name in ("numpy", "scipy", "gtsam", "av", "matplotlib"):
        try:
            module = __import__(module_name)
            line(True, "Python 模块 " + module_name, getattr(module, "__version__", ""))
        except Exception as error:
            line(False, "Python 模块 " + module_name, repr(error))
    for tool in ("ffmpeg", "ffprobe"):
        executable = shutil.which(tool)
        line(executable is not None, tool, executable or "PATH 中未找到")
    try:
        enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=10).stdout
        line("libx264" in enc, "FFmpeg 编码器 libx264")
        nvenc_ok = "h264_nvenc" in enc
    except (OSError, subprocess.SubprocessError) as error:
        line(False, "FFmpeg 编码器 libx264", repr(error))
        nvenc_ok = False
    try:
        dec = subprocess.run(["ffmpeg", "-hide_banner", "-decoders"], capture_output=True, text=True, timeout=10).stdout
        cuvid_ok = "h264_cuvid" in dec
    except (OSError, subprocess.SubprocessError):
        cuvid_ok = False
    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0) if gpu_count else "unknown"
            gpu_detail = f"PyTorch {torch.__version__} · {gpu_count}x {gpu_name}"
        else:
            gpu_detail = f"PyTorch {torch.__version__}（CUDA 不可用，自动回退 CPU）"
    except ImportError:
        gpu_detail = "未安装 PyTorch（自动回退 CPU）"
    except (OSError, RuntimeError) as error:
        gpu_detail = f"PyTorch CUDA 探测失败（自动回退 CPU：{error}）"
    hw_detail = f"cuvid={'是' if cuvid_ok else '否'}, nvenc={'是' if nvenc_ok else '否'}；{gpu_detail}"
    console.write(f"GPU 加速（可选）；{hw_detail}", state="正常")
    if not os.environ.get("ORB3_DIR"):
        line(False, "ORB3_DIR", "请通过已配置运行环境的命令入口启动")
    orb = orb_directory(os.environ).resolve()
    exe = orb_executable(orb)
    voc = orb_vocabulary(orb, os.environ).resolve()
    line(exe.is_file(), "x3_mono_slam", str(exe))
    line(voc.is_file(), "ORB 词袋", str(voc))
    map_exporter = orb_executable(orb, "umi_export_atlas")
    line(map_exporter.is_file(), "地图读取程序", str(map_exporter))
    if exe.is_file():
        environment = orb_child_environment(orb, os.environ)
        try:
            result = subprocess.run(
                [str(exe), "--help"], capture_output=True, text=True, env=environment, cwd=exe.parent, timeout=10
            )
        except (OSError, subprocess.SubprocessError) as error:
            line(False, "x3_mono_slam 可运行", str(error))
        else:
            line(
                result.returncode == 0,
                "x3_mono_slam 可运行",
                (result.stderr or result.stdout)[-300:] if result.returncode else "",
            )
    for path in (
        ORB_SETTINGS_ROOT / "front_x3_r1440_720.yaml",
        trajectory_calibration.DEFAULT_FRONT_MASK,
    ):
        line(path.is_file(), "配置文件 " + str(path.relative_to(PROJECT_ROOT)))
    try:
        devices = inventory.device_inventory()
        line(bool(devices), "设备档案", f"{len(devices)} 台相机")
        for device in devices:
            problems = device["errors"] + [version["error"] for version in device["versions"] if not version["ok"]]
            line(
                device["ok"],
                "  " + device["serial"],
                "; ".join(problems)
                if problems
                else f"状态 {device['status']}；工作镜头默认标定 {device['front_default']}",
            )
    except Exception as error:
        line(False, "设备档案", repr(error))
    console.write(
        "环境检查通过" if ok else "环境或设备档案检查失败；请按上方缺失项修复，依赖安装日志见 <deps>/logs/",
        state="完成" if ok else "失败",
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(check())
