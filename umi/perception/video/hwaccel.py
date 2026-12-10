"""NVIDIA 视频编解码硬件加速探测、流式解码与按需关键帧跳转。"""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
import importlib
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Literal

import numpy as np

from umi.config import operational_settings as settings

HwaccelMode = Literal['auto', 'cuda', 'cpu']
FlowBackend = Literal['lk_cpu', 'dis_cuda']


def configured_hwaccel(override: str | None = None) -> HwaccelMode:
    """读取当前生效的视频硬件编解码配置（支持显式覆盖与环境变量）。"""
    mode = (override or os.environ.get('UMI_VIDEO_HWACCEL') or settings.values('runtime')['video_hwaccel']).strip()
    if mode == 'auto':
        return 'auto'
    if mode == 'cuda':
        return 'cuda'
    if mode == 'cpu':
        return 'cpu'
    raise ValueError(f'无效的 video_hwaccel 策略：{mode!r}；可选 auto / cuda / cpu')


@lru_cache(maxsize=1)
def _nvidia_driver_ready() -> bool:
    """快速检测当前主机/容器是否具备可用的 NVIDIA 驱动与设备节点。"""
    if not (Path('/dev/nvidiactl').exists() or Path('/dev/nvidia0').exists()):
        return False
    if Path('/proc/driver/nvidia/version').is_file():
        return True
    if shutil.which('nvidia-smi') is None:
        return False
    try:
        proc = subprocess.run(
            ['nvidia-smi', '-L'],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return getattr(proc, 'returncode', None) == 0 and 'GPU ' in getattr(proc, 'stdout', '')
    except (OSError, subprocess.SubprocessError):
        return False


@lru_cache(maxsize=1)
def nvidia_gpu_count() -> int:
    """返回当前进程可见的 NVIDIA GPU 数量（遵守 CUDA_VISIBLE_DEVICES，无卡时为 0）。"""
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        tokens = [token.strip() for token in visible.split(',') if token.strip()]
        if not tokens or all(token.lower() in ('-1', 'none', 'nodevfiles') for token in tokens):
            return 0
        return len(tokens) if _nvidia_driver_ready() else 0
    if not _nvidia_driver_ready():
        return 0
    proc_gpus = Path('/proc/driver/nvidia/gpus')
    if proc_gpus.is_dir():
        try:
            count = sum(1 for _ in proc_gpus.iterdir())
            if count > 0:
                return count
        except OSError:
            pass
    if shutil.which('nvidia-smi') is not None:
        try:
            proc = subprocess.run(
                ['nvidia-smi', '-L'],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if getattr(proc, 'returncode', None) == 0:
                count = sum(1 for line in getattr(proc, 'stdout', '').splitlines() if line.startswith('GPU '))
                if count > 0:
                    return count
        except (OSError, subprocess.SubprocessError):
            pass
    return 1


@lru_cache(maxsize=1)
def torch_cuda_available() -> bool:
    """检测当前 Python 环境是否已安装 PyTorch 且 CUDA 设备可用。"""
    if not _nvidia_driver_ready():
        return False
    try:
        torch = importlib.import_module('torch')
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except (ImportError, OSError, RuntimeError):
        return False


@lru_cache(maxsize=1)
def pyav_cuvid_available() -> bool:
    """检测 PyAV h264_cuvid 硬件解码器是否可实际创建上下文。"""
    if not _nvidia_driver_ready():
        return False
    try:
        import av
    except ImportError:
        return False
    try:
        if 'h264_cuvid' not in av.codecs_available:
            return False
        av.Codec('h264_cuvid', 'r').create()
        return True
    except (av.FFmpegError, OSError, RuntimeError):
        return False


@lru_cache(maxsize=1)
def pyav_nvenc_available() -> bool:
    """检测 PyAV h264_nvenc 硬件编码器是否编译就绪且驱动可用。"""
    if not _nvidia_driver_ready():
        return False
    try:
        import av
    except ImportError:
        return False
    try:
        return 'h264_nvenc' in av.codecs_available
    except (av.FFmpegError, OSError, RuntimeError):
        return False


@lru_cache(maxsize=1)
def ffmpeg_cuda_available() -> tuple[bool, bool]:
    """返回外部 ffmpeg CLI 的 (cuda_hwaccel_ok, h264_nvenc_ok)。"""
    if not _nvidia_driver_ready() or shutil.which('ffmpeg') is None:
        return False, False
    try:
        hw_proc = subprocess.run(
            ['ffmpeg', '-hide_banner', '-hwaccels'],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        enc_proc = subprocess.run(
            ['ffmpeg', '-hide_banner', '-encoders'],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if getattr(hw_proc, 'returncode', None) != 0 or getattr(enc_proc, 'returncode', None) != 0:
            return False, False
        return ('cuda' in hw_proc.stdout.split()), ('h264_nvenc' in enc_proc.stdout)
    except (OSError, subprocess.SubprocessError):
        return False, False


def clear_caches() -> None:
    """清理硬件可用性探测缓存（供单元测试模拟无卡/有卡环境使用）。"""
    for fn in (
        _nvidia_driver_ready,
        nvidia_gpu_count,
        torch_cuda_available,
        pyav_cuvid_available,
        pyav_nvenc_available,
        ffmpeg_cuda_available,
    ):
        fn.cache_clear()


def use_pyav_cuvid(mode: str | None = None) -> bool:
    resolved = configured_hwaccel(mode)
    if resolved == 'cpu':
        return False
    ok = pyav_cuvid_available()
    if resolved == 'cuda' and not ok:
        raise RuntimeError('runtime.video_hwaccel=cuda 要求可用的 NVIDIA GPU 与 PyAV h264_cuvid 解码器')
    return ok


def use_pyav_nvenc(mode: str | None = None) -> bool:
    resolved = configured_hwaccel(mode)
    if resolved == 'cpu':
        return False
    ok = pyav_nvenc_available()
    if resolved == 'cuda' and not ok:
        raise RuntimeError('runtime.video_hwaccel=cuda 要求可用的 NVIDIA GPU 与 PyAV h264_nvenc 编码器')
    return ok


def use_ffmpeg_nvenc(mode: str | None = None) -> tuple[bool, bool]:
    """返回 ffmpeg CLI 应否启用 (cuda_decode, nvenc_encode)。"""
    resolved = configured_hwaccel(mode)
    if resolved == 'cpu':
        return False, False
    dec_ok, enc_ok = ffmpeg_cuda_available()
    if resolved == 'cuda' and not (dec_ok and enc_ok):
        raise RuntimeError('runtime.video_hwaccel=cuda 要求外部 ffmpeg 支持 -hwaccel cuda 与 h264_nvenc')
    return dec_ok, enc_ok


def resolve_flow_backend(requested: str, *, hwaccel: str | None = None) -> FlowBackend:
    """将 poster_vio.frontend.flow_backend ('auto' | 'lk_cpu' | 'dis_cuda') 解析为首轮执行后端。

    auto 模式下首轮始终先跑零启动开销的轻量 lk_cpu；仅当显式指定 dis_cuda 或后续触发盲区按需升级时才走 GPU 稠密光流。
    """
    _ = configured_hwaccel(hwaccel)
    if requested in ('lk_cpu', 'auto'):
        return 'lk_cpu'
    if requested == 'dis_cuda':
        if not torch_cuda_available():
            raise RuntimeError('poster_vio.frontend.flow_backend=dis_cuda 要求已安装 PyTorch 且 CUDA 设备可用')
        return 'dis_cuda'
    raise ValueError(f'未知的 poster_vio.frontend.flow_backend：{requested!r}')


def can_upgrade_flow_backend(requested: str, *, hwaccel: str | None = None) -> bool:
    """判断当前配置与机器环境在盲区/质量拒绝时是否允许从 lk_cpu 按需升级至 dis_cuda。"""
    if requested != 'auto':
        return False
    if configured_hwaccel(hwaccel) == 'cpu':
        return False
    return torch_cuda_available()


def flow_backend_identity(requested: str, *, hwaccel: str | None = None) -> str:
    """返回写入增量复用身份的实际光流策略标识。"""
    primary = resolve_flow_backend(requested, hwaccel=hwaccel)
    if primary == 'dis_cuda':
        return 'dis_cuda'
    if can_upgrade_flow_backend(requested, hwaccel=hwaccel):
        return 'lk_cpu+dis_cuda_fallback'
    return 'lk_cpu'


def wrap_nv12_full_range_luma(frame: Any) -> Any:
    """将 nv12 全色域（color_range==2 / JPEG）帧包装为等亮度 yuvj420p，避免 swscale 按 TV 色域拉伸灰度。"""
    if getattr(getattr(frame, 'format', None), 'name', None) != 'nv12' or getattr(frame, 'color_range', 0) != 2:
        return frame
    import av

    wrapped = av.VideoFrame(frame.width, frame.height, 'yuvj420p')
    src_y = np.ndarray((frame.height, frame.planes[0].line_size), np.uint8, buffer=frame.planes[0])
    dst_y = np.ndarray((wrapped.height, wrapped.planes[0].line_size), np.uint8, buffer=wrapped.planes[0])
    dst_y[:, :wrapped.width] = src_y[:, :frame.width]
    for uv_plane in (wrapped.planes[1], wrapped.planes[2]):
        np.ndarray((uv_plane.height, uv_plane.line_size), np.uint8, buffer=uv_plane).fill(128)
    return wrapped


def extract_luma_gray(frame: Any, *, reformatter: Any = None, threads: int = 1) -> np.ndarray:
    """直接提取 8-bit 亮度平面 Y（避免 4K swscale 多线程转换与 nv12 色彩范围偏差）。"""
    fmt = getattr(getattr(frame, 'format', None), 'name', None)
    if fmt in ('yuv420p', 'yuvj420p', 'yuv422p', 'yuvj422p', 'yuv444p', 'yuvj444p', 'nv12', 'nv21', 'gray'):
        plane = frame.planes[0]
        view = np.ndarray((frame.height, plane.line_size), dtype=np.uint8, buffer=plane)
        return np.array(view[:, :frame.width], dtype=np.uint8, copy=True)
    if reformatter is not None and hasattr(frame, 'format') and hasattr(frame, 'planes'):
        return reformatter.reformat(frame, format='gray', threads=threads).to_ndarray()
    return frame.to_ndarray(format='gray')


def _attach_stream_timing(frame: Any, stream: Any) -> Any:
    if frame.time_base is None and stream.time_base is not None:
        frame.time_base = stream.time_base
    if getattr(stream.codec_context, 'colorspace', None):
        frame.colorspace = stream.codec_context.colorspace
    src_fmt = getattr(getattr(stream.codec_context, 'format', None), 'name', '')
    if src_fmt.startswith('yuvj') or getattr(stream.codec_context, 'color_range', 0) == 2:
        frame.color_range = 2
    elif getattr(stream.codec_context, 'color_range', None):
        frame.color_range = stream.codec_context.color_range
    return frame


def iter_decoded_frames(
    container: Any,
    stream: Any,
    *,
    configure_sw: Any = None,
    hwaccel: str | None = None,
) -> Iterator[Any]:
    """顺序解码单路视频流：优先按配置使用 h264_cuvid，auto 模式下初始化异常自动回退软解。"""
    import av

    resolved_mode = configured_hwaccel(hwaccel)
    codec_name = getattr(stream.codec_context, 'name', '')
    sw_w = int(getattr(stream.codec_context, 'width', 0) or 0)
    sw_h = int(getattr(stream.codec_context, 'height', 0) or 0)
    # 4K (3840x1920) CPU-RAM frame consumers (ArUco / numpy slicing) decode faster via
    # multi-threaded CPU SIMD than single-engine NVDEC + PCIe dtoh readback; reserve cuvid
    # for explicit video_hwaccel='cuda' or lower-res streams where PCIe copy is negligible.
    auto_cuvid_worthwhile = resolved_mode == 'cuda' or (sw_w * sw_h <= 1920 * 1080)
    want_cuvid = (
        codec_name == 'h264'
        and sw_w >= 64
        and sw_h >= 64
        and auto_cuvid_worthwhile
        and use_pyav_cuvid(resolved_mode)
    )

    if want_cuvid:
        ctx = None
        yielded_any = False
        try:
            ctx = av.Codec('h264_cuvid', 'r').create()
            if stream.codec_context.extradata:
                ctx.extradata = stream.codec_context.extradata
            ctx.open()
            for packet in container.demux(stream):
                for frame in ctx.decode(packet):
                    yielded_any = True
                    yield _attach_stream_timing(frame, stream)
            return
        except (av.FFmpegError, OSError, RuntimeError):
            if resolved_mode == 'cuda' or yielded_any:
                raise
            container.seek(0)
        finally:
            if ctx is not None and hasattr(ctx, 'close'):
                try:
                    ctx.close()
                except (av.FFmpegError, OSError, RuntimeError):
                    pass

    if configure_sw is not None:
        configure_sw(stream)
    for frame in container.decode(stream):
        yield frame
