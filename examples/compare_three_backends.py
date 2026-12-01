"""在同一组合成 6-DoF 运动数据上并排对比三个平级后端的核心求解器。

直接调用仓内真实模块（无任何外部原片依赖），展示三套后端的核心数学差异：
1. `poster_vio`：海报角点 + 自然特征点 + 惯性预积分一次性联合 BA（已知海报尺寸直接米制化）。
2. `poster_independent`：单目无尺度 ORB 分段轨迹经 `fusion.alignment` 恢复未知尺度、重力与零偏，再做分段图融合。
3. `scene_map`：已有批次级米制场景地图（`VisualObservations(..., 'scene')`），经 `fixed_map.fusion` 固定场景系融合。

运行方式：
    .deps/env/bin/python examples/compare_three_backends.py
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys
from types import SimpleNamespace

import gtsam
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from umi.devices.x3.factory_geometry import Kb4Model
from umi.reconstruction.backends.poster_vio.constraints.schema import VioKeySpace
from umi.reconstruction.backends.poster_vio.initialize import align_inertial
from umi.reconstruction.estimation import poster_factors
from umi.reconstruction.estimation.fixed_map import fusion as fixed_map_fusion
from umi.reconstruction.estimation.fixed_map.geometry import VisualObservations
from umi.reconstruction.estimation.fusion.alignment import align_recording
from umi.reconstruction.estimation.fusion.models import FusionInputs
from umi.reconstruction.estimation.fusion.graph import optimize_fused_trajectory
from umi.reconstruction.estimation.fusion.solver import place_maps, recover_trajectory
from umi.reconstruction.estimation.inertial import build_inertial_graph


@dataclass(frozen=True)
class SyntheticScene:
    camera_times_s: np.ndarray
    imu: np.ndarray
    T_board_imu_gt: np.ndarray
    T_cam_imu: np.ndarray
    kb4: Kb4Model
    board_points_m: np.ndarray
    tag_pixels: np.ndarray
    natural_tracks: list[dict]
    true_scale: float
    true_acc_bias: np.ndarray
    true_gyro_bias: np.ndarray
    gravity_m_s2: float


def _trajectory_at(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """光滑且三轴旋转/加速度充分激励的解析 6-DoF 轨迹。"""
    t = np.asarray(t, dtype=float)
    rotvec = np.stack([0.20 * np.sin(1.1 * t), 0.24 * np.cos(1.3 * t), 0.18 * np.sin(0.9 * t)], axis=-1)
    rotations = Rotation.from_rotvec(rotvec).as_matrix()
    positions = np.stack([0.20 * np.sin(1.5 * t), 0.16 * np.cos(1.2 * t), -1.10 + 0.14 * np.sin(1.8 * t)], axis=-1)
    accelerations = np.stack([
        -0.20 * 1.5**2 * np.sin(1.5 * t),
        -0.16 * 1.2**2 * np.cos(1.2 * t),
        -0.14 * 1.8**2 * np.sin(1.8 * t),
    ], axis=-1)
    return rotations, positions, accelerations


def synthesize_scene(duration_s: float = 4.0, fps_hz: float = 30.0, imu_hz: float = 500.0) -> SyntheticScene:
    """构造同一物理运动下的 IMU、海报角点、自然点与场景观测。"""
    gravity_m_s2 = 9.80665
    gravity_world = np.array([0.0, 0.0, -gravity_m_s2])
    true_acc_bias = np.array([0.08, -0.05, 0.10])
    true_gyro_bias = np.array([0.004, -0.003, 0.005])

    camera_times_s = np.arange(0.0, duration_s + 1e-9, 1.0 / fps_hz)
    imu_times_s = np.arange(-0.02, duration_s + 0.02 + 1e-9, 1.0 / imu_hz)

    imu_rot, _, imu_acc_world = _trajectory_at(imu_times_s)
    eps = 1e-6
    rot_minus, _, _ = _trajectory_at(imu_times_s - eps)
    rot_plus, _, _ = _trajectory_at(imu_times_s + eps)
    gyro = np.array([
        Rotation.from_matrix(rot_minus[i].T @ rot_plus[i]).as_rotvec() / (2.0 * eps)
        for i in range(len(imu_times_s))
    ]) + true_gyro_bias
    acc = np.einsum('nji,nj->ni', imu_rot, imu_acc_world - gravity_world) + true_acc_bias
    imu = np.column_stack([imu_times_s, gyro, acc])

    cam_rot, cam_pos, _ = _trajectory_at(camera_times_s)
    T_board_imu_gt = np.broadcast_to(np.eye(4), (len(camera_times_s), 4, 4)).copy()
    T_board_imu_gt[:, :3, :3] = cam_rot
    T_board_imu_gt[:, :3, 3] = cam_pos

    T_cam_imu = np.eye(4)
    T_cam_imu[:3, 3] = np.array([0.02, -0.01, 0.01])
    kb4 = Kb4Model(fx=460.0, fy=460.0, cx=720.0, cy=720.0, k1=0.0, k2=0.0, k3=0.0, k4=0.0)

    centers = [(-0.22, -0.18), (0.22, -0.18), (0.22, 0.18), (-0.22, 0.18)]
    half = 0.075
    corners_local = np.array([[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]])
    tag_template = np.array([corners_local + np.array([cx, cy, 0.0]) for cx, cy in centers])  # (4, 4, 3)

    board_points_m = np.tile(tag_template, (len(camera_times_s), 1, 1))
    T_cam_board = T_cam_imu[None] @ np.linalg.inv(T_board_imu_gt)
    in_cam = np.einsum('nij,ncj->nci', T_cam_board[:, :3, :3], np.repeat(tag_template.reshape(-1, 3)[None], len(camera_times_s), axis=0))
    in_cam = in_cam + T_cam_board[:, None, :3, 3]
    tag_pixels = kb4.project(in_cam.reshape(-1, 3)).reshape(-1, 4, 2)

    landmarks = np.array([
        [-0.35, -0.25, 0.15], [0.35, -0.22, 0.25], [0.32, 0.28, 0.18], [-0.30, 0.30, 0.30],
        [-0.12, 0.24, 0.42], [0.15, -0.28, 0.35], [-0.25, 0.05, 0.22], [0.26, -0.04, 0.28],
    ])
    natural_tracks = []
    node_idx = np.arange(0, len(camera_times_s), 3)
    for track_id, pt in enumerate(landmarks):
        pts_cam = (T_cam_board[node_idx, :3, :3] @ pt) + T_cam_board[node_idx, :3, 3]
        natural_tracks.append(dict(
            track_id=track_id,
            node_indices=node_idx,
            pixels=kb4.project(pts_cam),
            initial_point_m=pt + np.array([0.015, -0.012, 0.02]),
        ))

    return SyntheticScene(
        camera_times_s=camera_times_s,
        imu=imu,
        T_board_imu_gt=T_board_imu_gt,
        T_cam_imu=T_cam_imu,
        kb4=kb4,
        board_points_m=board_points_m,
        tag_pixels=tag_pixels,
        natural_tracks=natural_tracks,
        true_scale=0.65,
        true_acc_bias=true_acc_bias,
        true_gyro_bias=true_gyro_bias,
        gravity_m_s2=gravity_m_s2,
    )


def _trajectory_errors(estimated: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    pos_rmse_m = float(np.sqrt(np.mean(np.sum((estimated[:, :3, 3] - truth[:, :3, 3])**2, axis=1))))
    rot_err_deg = np.degrees([
        Rotation.from_matrix(estimated[i, :3, :3].T @ truth[i, :3, :3]).magnitude()
        for i in range(len(truth))
    ])
    return pos_rmse_m, float(np.sqrt(np.mean(rot_err_deg**2)))


def _align_se3_kabsch(estimated: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """只拟合刚体 SE(3)（不缩放尺度），用于比较不同世界原点/偏航参考系下的轨迹精度。"""
    p_est = estimated[:, :3, 3]
    p_gt = truth[:, :3, 3]
    cov = (p_gt - p_gt.mean(axis=0)).T @ (p_est - p_est.mean(axis=0))
    u, _, vt = np.linalg.svd(cov)
    d = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
    rotation = u @ d @ vt
    translation = p_gt.mean(axis=0) - rotation @ p_est.mean(axis=0)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform[None] @ estimated


def run_poster_vio_core(scene: SyntheticScene, parameters, scene_parameters) -> dict:
    """1. poster_vio 核心：已知米制视觉位姿做惯性初始化，再将标签+自然点+IMU 放入一张联合图优化。"""
    rng = np.random.default_rng(7)
    n = len(scene.camera_times_s)
    noisy_poses = scene.T_board_imu_gt.copy()
    noisy_poses[:, :3, 3] += rng.normal(0.0, 0.003, size=(n, 3))
    noisy_poses[:, :3, :3] = np.einsum(
        'nij,njk->nik', noisy_poses[:, :3, :3], Rotation.from_rotvec(rng.normal(0.0, 0.003, size=(n, 3))).as_matrix()
    )

    fusion_params = replace(parameters.fusion, gravity_m_s2=scene.gravity_m_s2)
    gravity, acc_bias, velocities, init_ev = align_inertial(scene.camera_times_s, noisy_poses, scene.imu, fusion_params)
    gyro_bias = np.asarray(init_ev['initial_gyro_bias_rad_s'])

    keys = VioKeySpace.arm_inertial(0)
    graph, values = build_inertial_graph(
        scene.camera_times_s, scene.imu, Rotation.from_matrix(noisy_poses[:, :3, :3]),
        noisy_poses[:, :3, 3], velocities, fusion_params,
        pose_key_fn=keys.pose, velocity_key_fn=keys.velocity, bias_key_fn=keys.bias,
        gravity_m_s2=gravity, initial_acc_bias=acc_bias, initial_gyro_bias=gyro_bias,
    )
    values.insert(VioKeySpace.BOARD_KEY, gtsam.Pose3())
    graph.add(gtsam.NonlinearEqualityPose3(VioKeySpace.BOARD_KEY, gtsam.Pose3()))
    poster = scene_parameters.shared.poster
    poster_params = replace(poster, rear_rotation_refinement=replace(poster.rear_rotation_refinement, enabled=False))
    poster_factors.add_tag_factors(
        graph, pose_key=keys.pose, board_key=VioKeySpace.BOARD_KEY, rear_key=None,
        base_ext=scene.T_cam_imu, model=scene.kb4,
        points=scene.board_points_m, pixels=scene.tag_pixels,
        tag_indices=np.repeat(np.arange(n), 4), parameters=poster_params,
    )
    poster_factors.add_natural_track_factors(
        graph, values, pose_key_fn=keys.pose,
        point_key_fn=lambda tid: VioKeySpace.natural_point(0, 'rear', tid),
        T_camera_imu=scene.T_cam_imu, model=scene.kb4, tracks=scene.natural_tracks,
    )

    lm_params = gtsam.LevenbergMarquardtParams()
    lm_params.setMaxIterations(fusion_params.lm_iterations)
    arm_view = SimpleNamespace(arm='front', times_s=scene.camera_times_s, front_maps=())
    lm_params.setOrdering(VioKeySpace.elimination_ordering(
        values, (arm_view,), {'front': keys}, VioKeySpace.BOARD_KEY, {}))
    optimized = gtsam.LevenbergMarquardtOptimizer(graph, values, lm_params).optimize()
    est_poses = np.stack([optimized.atPose3(keys.pose(i)).matrix() for i in range(n)])
    pos_rmse_m, rot_rmse_deg = _trajectory_errors(est_poses, scene.T_board_imu_gt)
    return dict(backend='poster_vio', unknown_scale=False, pos_rmse_m=pos_rmse_m, rot_rmse_deg=rot_rmse_deg)


def run_poster_independent_core(scene: SyntheticScene, parameters) -> dict:
    """2. poster_independent 核心：对无尺度单目 ORB 位姿先对齐未知尺度与重力，再做分段图融合。"""
    R_world_map = Rotation.from_euler('ZYX', [0.45, -0.25, 0.35]).as_matrix()
    t_world_map = np.array([1.2, -0.7, 0.4])
    T_imu_cam = np.linalg.inv(scene.T_cam_imu)
    T_board_cam = scene.T_board_imu_gt @ T_imu_cam[None]

    front_obs = {}
    for idx in range(len(scene.camera_times_s)):
        R_mc = R_world_map.T @ T_board_cam[idx, :3, :3]
        p_mc = (R_world_map.T @ (T_board_cam[idx, :3, 3] - t_world_map)) / scene.true_scale
        front_obs[idx] = (p_mc, R_mc)

    cam_dict = {
        'q_xyzw': Rotation.from_matrix(T_imu_cam[:3, :3]).as_quat().tolist(),
        'p': T_imu_cam[:3, 3].tolist(),
    }
    inputs = FusionInputs(
        observations={'front': front_obs, 'rear': {}},
        map_ids={'front': dict.fromkeys(front_obs, 0), 'rear': {}},
        imu_video_clock=scene.imu,
        video_times_s=scene.camera_times_s,
        camera=cam_dict,
        rear_rotation=scene.T_cam_imu[:3, :3].T,
        rear_lever=scene.T_cam_imu[:3, 3],
    )
    traj_params = parameters.with_overrides({
        'shared.alignment.step_frames': 12,
        'shared.imu.gravity_m_s2': scene.gravity_m_s2,
        'shared.alignment.chains.split_rotation_deg': 25.0,
    })
    aligned = align_recording(inputs, traj_params, log=lambda *a, **kw: None)
    est_scale = float(aligned.estimates['front']['chains'][0]['scale'])
    placements = place_maps(aligned, traj_params, log=lambda *a, **kw: None)
    optimized = optimize_fused_trajectory(aligned, placements, traj_params, log=lambda *a, **kw: None)
    solution = recover_trajectory(aligned, placements, optimized, traj_params)
    aligned_to_board = _align_se3_kabsch(solution.T_world_imu, scene.T_board_imu_gt)
    pos_rmse_m, rot_rmse_deg = _trajectory_errors(aligned_to_board, scene.T_board_imu_gt)
    scale_rel_err = abs(est_scale - scene.true_scale) / scene.true_scale
    return dict(
        backend='poster_independent',
        unknown_scale=True,
        estimated_scale=est_scale,
        scale_rel_error=scale_rel_err,
        pos_rmse_m=pos_rmse_m,
        rot_rmse_deg=rot_rmse_deg,
    )


def run_scene_map_core(scene: SyntheticScene, parameters, scene_parameters) -> dict:
    """3. scene_map 核心：固定场景系已知米制定位结果直接作为 Pose3 先验融合 IMU（不再重定尺度）。"""
    T_scene_board = np.eye(4)
    # 固定场景建图已将 -Z 对齐重力方向，仅保留任意水平偏航角与平移原点
    T_scene_board[:3, :3] = Rotation.from_euler('Z', 0.7).as_matrix()
    T_scene_board[:3, 3] = np.array([1.8, -1.2, 0.5])
    T_scene_imu_gt = T_scene_board[None] @ scene.T_board_imu_gt
    T_scene_cam = T_scene_imu_gt @ np.linalg.inv(scene.T_cam_imu)[None]

    rng = np.random.default_rng(19)
    n = len(scene.camera_times_s)
    noisy_cam = T_scene_cam.copy()
    noisy_cam[:, :3, 3] += rng.normal(0.0, 0.004, size=(n, 3))
    noisy_cam[:, :3, :3] = np.einsum(
        'nij,njk->nik', noisy_cam[:, :3, :3], Rotation.from_rotvec(rng.normal(0.0, 0.005, size=(n, 3))).as_matrix()
    )
    obs = VisualObservations(scene.camera_times_s, noisy_cam, np.arange(n), 'scene')
    fused = fixed_map_fusion.fuse(
        scene.camera_times_s,
        scene.imu,
        {'front': obs},
        {'front': scene.T_cam_imu},
        replace(parameters.fusion, gravity_m_s2=scene.gravity_m_s2),
        replace(parameters.shared.zupt, enabled=False),
        scene_parameters,
    )
    pos_rmse_m, rot_rmse_deg = _trajectory_errors(fused.T_reference_imu, T_scene_imu_gt)
    return dict(backend='scene_map', unknown_scale=False, pos_rmse_m=pos_rmse_m, rot_rmse_deg=rot_rmse_deg)


def run_comparison() -> dict[str, dict]:
    """在同一段合成 6-DoF 数据上运行三个平级后端核心并汇总精度指标。"""
    scene = synthesize_scene()
    from umi.config.reconstruction import load_reconstruction
    scene_parameters = load_reconstruction()
    return {
        'poster_vio': run_poster_vio_core(scene, scene_parameters, scene_parameters),
        'poster_independent': run_poster_independent_core(scene, scene_parameters),
        'scene_map': run_scene_map_core(scene, scene_parameters, scene_parameters),
    }


def main() -> None:
    results = run_comparison()
    print('=== 三套平级后端同数据核心原理对比（合成 6-DoF 运动）===')
    print(f'{"后端":<20} | {"求解未知尺度":<12} | {"位置 RMSE (mm)":<14} | {"旋转 RMSE (°)":<13} | 备注')
    print('-' * 82)
    for name, item in results.items():
        note = (
            f'恢复尺度 {item["estimated_scale"]:.4f} (真值 0.6500, 误差 {item["scale_rel_error"]:.2%})'
            if item['unknown_scale']
            else '直接使用米制视觉观测与 IMU 融合'
        )
        print(
            f'{name:<20} | {str(item["unknown_scale"]):<12} | '
            f'{item["pos_rmse_m"] * 1000:>11.3f} mm | '
            f'{item["rot_rmse_deg"]:>10.3f} ° | {note}'
        )


if __name__ == '__main__':
    main()
