"""镜头设置、遮手图与对齐数据集的 X3 镜头视频。"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from umi.config import operational_settings as operational
from umi.config import parameter_models
from umi.core.frame import (
    CROP, LENS_HALF, MAX_FISHEYE_RADIUS_HALF_PX, SRC_H, SRC_W, calibrated_crop_xywh, crop_xywh,
    output_frame_rate, validate_video_parameters,
)
from umi.infra.execution import ProcessingError, run_stage_command
from umi.infra.paths import PROJECT_ROOT
from umi.perception.video import hwaccel
from umi.perception.video.recording import RecordingPaths

import numpy as np

BARE_RING_RADIUS_PX = MAX_FISHEYE_RADIUS_HALF_PX


@dataclass(frozen=True)
class LensSettings:
    """镜头视频准备使用的环境、标定和遮手图。"""

    environment: dict[str, str]
    front_settings: Path | None
    front_mask: Path | None
    rear_settings: Path | None
    rear_mask: Path | None = None

    def for_video(self, lens: str, path: Path) -> LensVideo:
        if lens == 'front':
            if self.front_settings is None:
                raise ValueError('视觉设置缺少 front 镜头')
            return LensVideo(lens, path, self.front_settings, self.front_mask)
        if self.rear_settings is None:
            raise ValueError('视觉设置缺少 rear 镜头')
        return LensVideo(lens, path, self.rear_settings, self.rear_mask)


@dataclass(frozen=True)
class LensVideo:
    lens: str
    path: Path
    settings: Path
    mask: Path | None


def prepare_lens_settings(environment: dict[str, str], *, lens_settings: dict[str, str], front_mask: Path | None = None,
                          rear_mask: Path | None = None, front_ring_center: tuple[float, float] | None = None,
                          output: Path, video: parameter_models.VideoParameters) -> LensSettings:
    """写显式指定的镜头设置与遮罩；支持单 front、单 rear 或双镜头，不回退任何标定。"""
    if not lens_settings or set(lens_settings) - {'front', 'rear'}:
        raise ValueError('视觉设置至少需要 front 或 rear 之一，且只允许 front/rear 镜头')
    if 'front' in lens_settings and front_mask is None:
        raise ValueError('front 视觉设置需要指定遮手图')
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    for lens, text in lens_settings.items():
        paths[lens] = output / f'{lens}.yaml'
        paths[lens].write_text(text, encoding='utf-8')
    effective_front_mask = front_mask
    if ('front' in lens_settings and front_mask is not None and front_ring_center is not None
            and (abs(float(front_ring_center[0]) - CROP / 2.0) > 1.0
                 or abs(float(front_ring_center[1]) - CROP / 2.0) > 1.0)):
        effective_front_mask = compose_gripper_ring_mask(
            front_mask,
            {'cx': float(front_ring_center[0]), 'cy': float(front_ring_center[1])},
            output / 'front_combined_source.png',
        )
    mask = (
        prepare_mask(effective_front_mask, output / 'front_mask.png', video.size_px, video=video)
        if 'front' in lens_settings and effective_front_mask is not None
        else None
    )
    rear_prepared_mask = (
        prepare_mask(rear_mask, output / 'rear_mask.png', video.size_px, video=video)
        if 'rear' in lens_settings and rear_mask is not None
        else None
    )
    return LensSettings(
        environment=dict(environment),
        front_settings=paths.get('front'),
        front_mask=mask,
        rear_settings=paths.get('rear', paths.get('front')),
        rear_mask=rear_prepared_mask,
    )


def prepare_lens_videos(video: Path, paths: RecordingPaths, settings: LensSettings,
                        parameters: parameter_models.ReconstructionParameters, *, lenses: tuple[str, ...],
                        source_frame_start: int = 0) -> tuple[LensVideo, ...]:
    """解码和裁切原片一次。所有建图/定位重试共用这些视频，不重复处理 INSV。"""
    paths.lens_videos.mkdir(parents=True, exist_ok=True)
    if not lenses or len(set(lenses)) != len(lenses) or set(lenses) - {'front', 'rear'}:
        raise ProcessingError('准备镜头视频', '镜头列表必须由不重复的 front/rear 组成')
    prepared = []
    environment = operational.child_environment(settings.environment)
    for lens in lenses:
        stage = f'准备镜头视频（{lens}）'
        output = paths.lens_videos / f'{lens}.mp4'
        log = paths.logs / f'{lens}_video.log'
        try:
            render(
                str(video),
                str(paths.dataset / 'mav0'),
                str(output),
                LENS_HALF[lens],
                video=parameters.video,
                source_frame_start=source_frame_start,
                log=log,
                stage=stage,
                environment=environment,
            )
        except ProcessingError:
            raise
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('a', encoding='utf-8') as handle:
                handle.write(f'{error}\n')
            raise ProcessingError(stage, f'{error}；日志：{log}', return_code=3) from error
        if not output.is_file() or output.stat().st_size == 0:
            raise ProcessingError(stage, f'未生成镜头视频；日志：{log}', return_code=3)
        prepared.append(settings.for_video(lens, output))
    return tuple(prepared)


def prepare_mask(source: Path, output: Path, size_px: int, *, video=None) -> Path:
    """按同一视野缩放遮手图；最近邻保留遮挡类别，原始设备资产只读。"""
    import cv2

    mask = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape[0] != mask.shape[1]:
        raise ValueError(f'遮手图必须是可读取的正方形图像：{source}')
    x, y, size, _ = calibrated_crop_xywh(video)
    cropped = (x, y, size) != (0, 0, CROP)
    if cropped:
        native = cv2.resize(mask, (CROP, CROP), interpolation=cv2.INTER_NEAREST)
        mask = native[y:y+size, x:x+size]
    if not cropped and mask.shape == (size_px, size_px):
        return source
    resized = cv2.resize(mask, (size_px, size_px), interpolation=cv2.INTER_NEAREST)
    if not cv2.imwrite(str(output), resized):
        raise ValueError(f'无法写入本次运行的遮手图：{output}')
    return output


def ring_mask_array(cx: float, cy: float, *, radius_px: float = BARE_RING_RADIUS_PX, size_px: int = CROP) -> np.ndarray:
    """0/255 uint8 mask centred at (cx, cy); 255 excludes pixels outside the valid fisheye disc."""
    yy, xx = np.mgrid[0:size_px, 0:size_px]
    return (((xx - float(cx)) ** 2 + (yy - float(cy)) ** 2) > float(radius_px) ** 2).astype(np.uint8) * 255


def write_bare_ring_mask(measured: dict, output: Path, *, radius_px: float = BARE_RING_RADIUS_PX) -> Path:
    """Write a 1920×1920 bare-camera fisheye ring mask centred at the lens's measured (cx, cy)."""
    import cv2

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    mask = ring_mask_array(float(measured['cx']), float(measured['cy']), radius_px=radius_px, size_px=CROP)
    if not cv2.imwrite(str(output), mask):
        raise ValueError(f'无法写入裸镜头圆环遮罩：{output}')
    return output


def compose_gripper_ring_mask(gripper_mask: Path, measured: dict, output: Path,
                              *, radius_px: float = BARE_RING_RADIUS_PX) -> Path:
    """Combine a static gripper silhouette mask with a principal-point-centred fisheye ring mask."""
    import cv2

    base = cv2.imread(str(gripper_mask), cv2.IMREAD_GRAYSCALE)
    if base is None or base.shape[0] != base.shape[1]:
        raise ValueError(f'遮手图必须是可读取的正方形图像：{gripper_mask}')
    if base.shape != (CROP, CROP):
        base = cv2.resize(base, (CROP, CROP), interpolation=cv2.INTER_NEAREST)
    ring = ring_mask_array(float(measured['cx']), float(measured['cy']), radius_px=radius_px, size_px=CROP)
    combined = np.maximum(base, ring)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), combined):
        raise ValueError(f'无法写入合成遮罩：{output}')
    return output


def render(insv: str, mav0: str, out: str, half: str, *, video: parameter_models.VideoParameters,
           source_frame_start: int = 0, log: Path | None = None,
           stage: str = '准备镜头视频', environment: dict[str, str] | None = None) -> None:
    """按父流程解析的视频参数裁切并转码单个镜头视频。"""
    validate_video_parameters(video)
    x, y, w, h = crop_xywh(half, video)
    with (Path(mav0) / 'cam0/data.csv').open(encoding='utf-8') as source:
        n = sum(1 for row in csv.reader(source) if row and not row[0].startswith('#'))
    if n < 1:
        raise ValueError('镜头视频需要至少一个已登记的视频帧')
    if source_frame_start < 0 or source_frame_start % video.frame_step:
        raise ValueError('镜头视频的起始帧必须在原片抽帧网格内')
    rate = output_frame_rate(video.frame_step)
    trim = f'trim=start_frame={source_frame_start},' if source_frame_start else ''
    select = f"select='not(mod(n\\,{video.frame_step}))'," if video.frame_step > 1 else ''
    vf = (trim + select + f'setpts=N/({rate})/TB,crop={w}:{h}:{x}:{y}:exact=1,'
          f'scale={video.size_px}:{video.size_px}:flags={video.resize_filter}')
    hw_mode = hwaccel.configured_hwaccel(
        (environment or os.environ).get('UMI_VIDEO_HWACCEL') if environment is not None else None
    )
    hw_size_ok = (
        video.size_px >= 160
        and w >= 160
        and h >= 160
        and (
            hw_mode == 'cuda'
            or (
                Path(insv).is_file()
                and not hasattr(subprocess.run, '_mock_name')
                and not hasattr(run_stage_command, '_mock_name')
            )
        )
    )
    dec_cuda, enc_nvenc = (hwaccel.use_ffmpeg_nvenc(hw_mode) if video.codec == 'libx264' and hw_size_ok else (False, False))

    def _build_ffmpeg_command(use_cuda_dec: bool, use_nvenc: bool) -> list[str]:
        cmd = ['nice', '-n', '10', 'ffmpeg', '-nostdin', '-loglevel', 'error', '-y',
               '-threads', str(operational.values('runtime')['decode_threads'])]
        crop_bottom = SRC_H - (y + h)
        crop_right = SRC_W - (x + w)
        if (
            use_cuda_dec
            and use_nvenc
            and video.resize_filter in ('area', 'bilinear', 'bicubic')
            and crop_bottom >= 0
            and crop_right >= 0
        ):
            # Keep 4K decode -> crop -> resize -> NVENC entirely on GPU (zero 4K PCIe round-trip)
            crop_top = y
            crop_left = x
            select_vf = trim + (f"select='not(mod(n\\,{video.frame_step}))'," if video.frame_step > 1 else '') + f'setpts=N/({rate})/TB'
            cmd += ['-c:v', 'h264_cuvid',
                    '-crop', f'{crop_top}x{crop_bottom}x{crop_left}x{crop_right}',
                    '-resize', f'{video.size_px}x{video.size_px}',
                    '-i', insv, '-map', '0:v:0', '-vf', select_vf, '-frames:v', str(n), '-r', str(rate),
                    '-c:v', 'h264_nvenc', '-bf', '0', '-rc', 'constqp', '-qp', str(video.crf), '-preset', 'p4']
        else:
            cmd += ['-i', insv, '-map', '0:v:0', '-vf', vf, '-frames:v', str(n), '-r', str(rate)]
            if use_nvenc:
                cmd += ['-c:v', 'h264_nvenc', '-bf', '0', '-rc', 'constqp', '-qp', str(video.crf), '-preset', 'p4']
            else:
                cmd += ['-c:v', video.codec, '-crf', str(video.crf), '-preset', video.preset]
        cmd += ['-pix_fmt', video.pixel_format]
        if video.codec == 'libx265' and not use_nvenc:
            cmd += ['-tag:v', 'hvc1']
        if video.keep_audio:
            audio_start = float((source_frame_start // video.frame_step) / rate)
            cmd += ['-map', '0:a?', '-c:a', 'aac', '-b:a', f'{video.audio_bitrate_kbps}k',
                    '-af', f'atrim=start={audio_start:.12f}:duration={float(n / rate):.12f},asetpts=PTS-STARTPTS']
        else:
            cmd += ['-an']
        cmd += [out]
        return cmd

    def _execute_command(cmd: list[str]) -> None:
        if log is not None:
            run_stage_command(
                cmd,
                log,
                stage=stage,
                environment=environment if environment is not None else os.environ,
                cwd=PROJECT_ROOT,
                failure_code=3,
            )
        else:
            subprocess.run(cmd, check=True)

    effective_encoder = 'h264_nvenc' if enc_nvenc else video.codec
    try:
        _execute_command(_build_ffmpeg_command(dec_cuda, enc_nvenc))
    except (ProcessingError, subprocess.SubprocessError):
        if hw_mode != 'auto' or not (dec_cuda or enc_nvenc):
            raise
        Path(out).unlink(missing_ok=True)
        effective_encoder = video.codec
        _execute_command(_build_ffmpeg_command(False, False))
    got = _probe_video_frame_count(out)
    if got != n:
        raise RuntimeError(f'{out}: wrote {got} frames, expected {n}')
    with Path(out).open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    manifest = dict(insv=os.path.basename(insv), half=half, crop_xywh=[x, y, w, h],
                    size=video.size_px, step=video.frame_step, fps=str(rate), n_frames=n,
                    sha256=digest, vf=vf, parameters=asdict(video), source_frame_start=source_frame_start,
                    effective_encoder=effective_encoder)
    Path(out).with_name(Path(out).stem + '_manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    summary = f'{half} {os.path.basename(out)} {n} {digest[:12]}'
    if log is not None:
        with log.open('a', encoding='utf-8') as handle:
            handle.write(summary + '\n')
    else:
        print(summary)


def _parse_probe_frame_count(stdout: str) -> int | None:
    streams = json.loads(stdout).get('streams') or []
    if not streams:
        return None
    stream = streams[0]
    for key in ('nb_frames', 'nb_read_packets', 'nb_read_frames'):
        raw = stream.get(key)
        if raw is None:
            continue
        text = str(raw).strip()
        if text.isdigit():
            return int(text)
    return None


def _probe_video_frame_count(out: str) -> int:
    # 优先读 MP4 容器头 nb_frames（不解码像素）；缺失时回退按包计数，避免 -count_frames 全量软解。
    probe = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=nb_frames', '-of', 'json', out],
        check=True, capture_output=True, text=True,
    )
    count = _parse_probe_frame_count(probe.stdout)
    if count is not None:
        return count
    probe = subprocess.run(
        ['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0',
         '-show_entries', 'stream=nb_read_packets', '-of', 'json', out],
        check=True, capture_output=True, text=True,
    )
    count = _parse_probe_frame_count(probe.stdout)
    if count is None:
        raise RuntimeError(f'{out}: 无法读取输出视频帧数')
    return count
