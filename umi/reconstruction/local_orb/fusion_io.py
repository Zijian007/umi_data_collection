"""Read segment-engine inputs and serialize the solved trajectory."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from umi.core.timing import canonical_to_video_seconds, euroc_ns_to_seconds, video_to_canonical_seconds
from umi.devices.calibration_assets import read_basalt
from umi.reconstruction.estimation.fusion.models import FusionInputs, FusionOutput, FusionSolution
from umi.reconstruction.estimation.map_information import camera_covariance


def read_imu_video_clock(path: Path, offset_ns: int) -> np.ndarray:
    with path.open() as stream:
        imu = np.array([[float(x) for x in row] for row in csv.reader(stream) if row and not row[0].startswith('#')])
    if imu.ndim != 2 or imu.shape[1] != 7:
        raise ValueError('IMU 文件缺少时间或三轴角速度及加速度')
    imu[:, 0] = euroc_ns_to_seconds(imu[:, 0], camera_offset_ns=offset_ns)
    return imu


def read_video_times(path: Path) -> np.ndarray:
    with path.open() as stream:
        return canonical_to_video_seconds([float(row['t_canonical_s']) for row in csv.DictReader(stream)])


def _read_lens_observations(path: Path | None, *, include: bool, collect_covariances: bool) -> tuple[dict, dict, dict]:
    observations, map_ids, covariances = {}, {}, {}
    if path is None or not include:
        return observations, map_ids, covariances
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row['ok'] != '1' or row.get('state', '2') != '2':
                continue
            frame_index = int(row['frame_idx'])
            observations[frame_index] = (
                np.array([float(row[column]) for column in ('tx', 'ty', 'tz')]),
                Rot.from_quat([float(row[column]) for column in ('qx', 'qy', 'qz', 'qw')]).as_matrix(),
            )
            if collect_covariances and row.get('camera_information'):
                covariance = camera_covariance(row['camera_information'])
                if covariance is not None:
                    covariances[frame_index] = covariance
            if row.get('map'):
                map_ids[frame_index] = row['map']
    return observations, map_ids, covariances


def load_inputs(*, front_frames: Path | None = None, rear_frames: Path | None = None, imu_csv: Path, camera_json: Path,
                offset_ns: int, rear_quaternion: list[float], rear_lever: list[float],
                use_rear: bool, times_csv: Path | None = None) -> FusionInputs:
    camera = read_basalt(camera_json)
    if camera['cam_time_offset_ns'] != offset_ns:
        raise ValueError('时间偏移与所选相机标定不一致')
    rear_obs, rear_maps, _ = _read_lens_observations(rear_frames, include=use_rear, collect_covariances=False)
    front_obs, front_maps, front_covariances = _read_lens_observations(
        front_frames, include=True, collect_covariances=True)
    observations = {'rear': rear_obs, 'front': front_obs}
    map_ids = {'rear': rear_maps, 'front': front_maps}
    imu = read_imu_video_clock(imu_csv, offset_ns)
    times = read_video_times(times_csv) if times_csv is not None else None
    return FusionInputs(observations, map_ids, imu, times, camera,
                        Rot.from_quat(rear_quaternion).as_matrix(), np.array(rear_lever), front_covariances=front_covariances)


def write_solution(solution: FusionSolution, output: Path) -> FusionOutput:
    """保持原轨迹精度、辅助 CSV 字段与 JSON 结构；求解成功后才创建输出。"""
    output.mkdir(parents=True, exist_ok=True)
    tum = np.empty((len(solution.video_times_s), 8))
    with (output/'traj_tum.txt').open('w') as fo:
        fo.write('# t x y z qx qy qz qw | T_WI, W gravity-aligned metric, front+rear relocalization + IMU, piecewise map placement (KIWI-style, ours) | canonical s\n')
        for k, time in enumerate(video_to_canonical_seconds(solution.video_times_s)):
            q = Rot.from_matrix(solution.T_world_imu[k,:3,:3]).as_quat()
            p = solution.T_world_imu[k,:3,3]
            line = '%.9f %.9f %.9f %.9f %.9f %.9f %.9f %.9f\n' % (time, *p, *q)
            fo.write(line)
            tum[k] = [float(value) for value in line.split()]
    cols = 't,px,py,pz,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,qx,qy,qz,qw,pstd_x,pstd_y,pstd_z,n_msckf,n_slam,dt_cam_imu,rItoC_x,rItoC_y,rItoC_z,pIinC_x,pIinC_y,pIinC_z,fx,fy,cx,cy,k1,k2,k3,k4,init_time,imu_t_last'.split(',')
    with (output/'state.csv').open('w') as fo:
        fo.write(','.join(cols)+'\n')
        for k, time in enumerate(video_to_canonical_seconds(solution.video_times_s)):
            p = solution.T_world_imu[k,:3,3]
            q = Rot.from_matrix(solution.T_world_imu[k,:3,:3]).as_quat()
            v = solution.velocities[k]
            bg = solution.gyro_biases[k]
            ba = solution.acc_biases[k]
            d = dict.fromkeys(cols, 0.0)
            d.update(t=time, px=p[0], py=p[1], pz=p[2], vx=v[0], vy=v[1], vz=v[2], qx=q[0], qy=q[1], qz=q[2], qw=q[3],
                     bgx=bg[0], bgy=bg[1], bgz=bg[2], bax=ba[0], bay=ba[1], baz=ba[2], init_time=float(video_to_canonical_seconds(0.)), imu_t_last=time)
            fo.write(','.join('%.9g' % d[c] for c in cols)+'\n')
    with (output/'seg_placement.csv').open('w') as fo:
        fo.write('lens,chain,sid,k0,k1,t0_s,t1_s,scale_init,scale,R_change_deg,tx,ty,tz\n')
        for row in solution.segments:
            fo.write('%s,%d,%d,%d,%d,%.3f,%.3f,%.6g,%.6g,%.3f,%.5f,%.5f,%.5f\n' % row)
    (output/'fuse_info.json').write_text(json.dumps(solution.evidence, indent=1))
    return FusionOutput(tum, solution.evidence)
