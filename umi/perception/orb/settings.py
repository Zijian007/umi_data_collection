"""ORB-SLAM3 配置文本与镜头视频的裁剪、缩放和内参约定。"""

import re
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from umi.core.frame import CROP, output_frame_rate, scale_intrinsics, validate_video_size, video_intrinsics
from umi.devices.calibration_assets import CalibrationError
from umi.infra.paths import ORB_SETTINGS_ROOT

FRONT_SETTINGS_TEMPLATE = ORB_SETTINGS_ROOT / 'front_x3_r1440_720.yaml'


def _replace_scalars(text: str, values: dict) -> str:
    for key, value in values.items():
        text, count = re.subn(rf'(?m)^({re.escape(key)}: )\S+$', lambda m: m[1] + str(value), text)
        if count != 1:
            raise CalibrationError(f'SLAM 模板应且仅应包含一行 {key}')
    return text


def _image_size(text: str) -> int:
    width = re.findall(r'(?m)^Camera.width: (\d+)$', text)
    height = re.findall(r'(?m)^Camera.height: (\d+)$', text)
    if len(width) != 1 or width != height:
        raise CalibrationError('SLAM 模板必须包含唯一的正方形图像尺寸')
    size = int(width[0])
    validate_video_size(size)
    return size


def yaml_text(calib_info: dict, *, size_px: int | None = None, video=None) -> str:
    """实测标定 → 指定尺寸的 SLAM 内参；省略尺寸仅用于核对旧包的模板规格。"""
    template_text = FRONT_SETTINGS_TEMPLATE.read_text(encoding='utf-8')
    size_px = _image_size(template_text) if size_px is None else size_px
    validate_video_size(size_px)
    T_imu_camera = np.eye(4)
    T_imu_camera[:3, :3] = Rot.from_quat(calib_info['q_xyzw']).as_matrix()
    T_imu_camera[:3, 3] = calib_info['p']
    intrinsics = {key: calib_info[key] for key in ('fx', 'fy', 'cx', 'cy')}
    scaled = video_intrinsics(intrinsics, video) if video else scale_intrinsics(intrinsics, CROP, size_px)
    vals = {
        **scaled,
        'k1': calib_info['k'][0],
        'k2': calib_info['k'][1],
        'k3': calib_info['k'][2],
        'k4': calib_info['k'][3],
    }
    template_text = _replace_scalars(
        template_text,
        {
            **{f'Camera1.{key}': f'{value:.12f}' for key, value in vals.items()},
            'Camera.width': size_px,
            'Camera.height': size_px,
        },
    )
    rows = [', '.join('%.12f' % x for x in T_imu_camera[i]) for i in range(4)]
    block = 'data: [' + ',\n          '.join(rows) + ']'
    template_text, match_count = re.subn(
        r'(?s)(IMU\.T_b_c1:.*?)data: \[.*?\]', lambda m: m.group(1) + block, template_text, count=1
    )
    if match_count != 1:
        raise CalibrationError('样例 YAML 缺少 IMU.T_b_c1 配置块')
    return template_text


def slam_settings_text(calib_info: dict, parameters, *, rear: bool = False) -> str:
    """Measured camera geometry + this run's algorithm parameters -> ORB YAML."""
    video_params = parameters.recording.video
    size = video_params.size_px
    validate_video_size(size)
    if rear:
        # 环境镜头只有样例模板；按其原始尺寸转换，不借用工作镜头的实测内参。
        txt = (ORB_SETTINGS_ROOT / 'rear_basalt065_720.yaml').read_text()
        intrinsics = {
            key: float(re.search(rf'(?m)^Camera1\.{key}: (\S+)$', txt)[1]) for key in ('fx', 'fy', 'cx', 'cy')
        }
        scaled = video_intrinsics(intrinsics, video_params, source_px=_image_size(txt))
        txt = _replace_scalars(
            txt,
            {
                **{f'Camera1.{key}': f'{value:.12f}' for key, value in scaled.items()},
                'Camera.width': size,
                'Camera.height': size,
            },
        )
    else:
        txt = yaml_text(calib_info, size_px=size, video=video_params)
    # ORB Settings::readParameter<int> requires an integer nominal frame rate.
    # Video encoding and fusion retain their exact fractional rate and timestamps.
    nominal_fps = max(1, round(output_frame_rate(video_params.frame_step)))
    txt = _replace_scalars(txt, {'Camera.fps': nominal_fps})
    orb_params = parameters.shared.orb
    knobs = {
        'ORBextractor.nFeatures': orb_params.features,
        'ORBextractor.scaleFactor': orb_params.scale_factor,
        'ORBextractor.nLevels': orb_params.levels,
        'ORBextractor.iniThFAST': orb_params.initial_fast,
        'ORBextractor.minThFAST': orb_params.minimum_fast,
        'System.thFarPoints': orb_params.far_points_map_units,
    }
    return txt + '\n' + '\n'.join(f'{key}: {value}' for key, value in knobs.items()) + '\n'
