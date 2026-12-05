"""Per-frame camera pose from the AprilGrid board (KB4 intrinsics + PnP), coverage and a metric trajectory reference.

SQPnP and the two IPPE solutions are candidates. Outliers are rejected on normalised reprojection error, then SQPnP
is solved again and refined with Levenberg-Marquardt. The board pose is metric and independent of the IMU and of the
trajectory, so the C recording can check a new calibration against it.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from umi.calibration.models import Kb4
from umi.config import loader as config
from umi.config import parameter_models
from umi.core.frame import SRC_H
from umi.devices.x3.factory_geometry import Kb4Model

# Half the original square lens image (960 px for 1920x1920 full half-frame).
COVERAGE_RADIUS_PX = SRC_H / 2
_PNP_PARAXIAL_RADIUS_PX = 680.0
_PNP_BASE_SIGMA_PX = 0.6
_PNP_SIGMA_PER_RADIUS_PX = 20.0
FOV_BANDS_DEG = ((0.0, 40.0), (40.0, 60.0), (60.0, 75.0), (75.0, 85.0), (85.0, 95.0))


def board_corner_sigma_px(uv: np.ndarray, kb4: Kb4) -> np.ndarray:
    """Radially growing corner sigma (px) centred at (cx, cy) to downweight outer fisheye pupil shift."""
    uv = np.asarray(uv, dtype=float)
    radius = np.hypot(uv[..., 0] - kb4.cx, uv[..., 1] - kb4.cy)
    overshoot = np.maximum(0.0, radius / _PNP_PARAXIAL_RADIUS_PX - 1.0)
    return np.hypot(_PNP_BASE_SIGMA_PX, _PNP_SIGMA_PER_RADIUS_PX * overshoot)


def read_kb4(calib_json: Path) -> Kb4:
    d = json.loads(Path(calib_json).read_text(encoding="utf-8"))
    k = (d.get("value0") or d)["intrinsics"][0]["intrinsics"]
    return Kb4(*(float(k[name]) for name in Kb4._fields))


def kb4_unproject(uv: np.ndarray, kb4: Kb4) -> np.ndarray:
    """Unit bearings, preserving theta > pi/2 and negative z (no OpenCV clipping)."""
    return Kb4Model(*kb4).unproject(uv)


def grid_points_3d(grid: dict) -> dict:
    """tag_id -> 4x3 corners in the board frame (metres); order BL,BR,TR,TL; tag0 bottom-left, +x right, +y up."""
    s = grid["tagSize"]
    pitch = s * (1 + grid["tagSpacing"])
    out = {}
    for r in range(grid["tagRows"]):
        for c in range(grid["tagCols"]):
            x, y = c * pitch, r * pitch
            out[r * grid["tagCols"] + c] = np.array([[x, y, 0], [x + s, y, 0], [x + s, y + s, 0], [x, y + s, 0]], float)
    return out


def pnp_from_detections(dets: dict, kb4: Kb4, pts3d: dict, *, parameters: parameter_models.BoardParameters | None = None) -> dict | None:
    """dets = {tag_id: 4x2 pixel corners (BL,BR,TR,TL)} -> camera pose in the board frame T_bc (metres)."""
    parameters = parameters or config.load("calibration").values.board
    min_tags, inlier_thresh = parameters.minimum_pnp_tags, parameters.normalized_inlier_threshold
    ids = [i for i in dets if i in pts3d]
    if len(ids) < min_tags:
        return None
    board_object_points = np.concatenate([pts3d[i] for i in ids], 0)
    img = np.concatenate([dets[i] for i in ids], 0)
    b = kb4_unproject(img, kb4)
    # The PnP initializer is a forward virtual pinhole. Exclude backward rays
    # explicitly here, rather than folding them into fabricated forward bearings.
    keep = np.isfinite(b).all(axis=1) & (b[:, 2] > parameters.minimum_bearing_z)
    if keep.sum() < 4 * min_tags:
        return None
    n = b[keep, :2] / b[keep, 2:3]
    objk = board_object_points[keep]
    cands = []
    try:
        ok, rvec, tvec = cv2.solvePnP(objk, n, np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            cands.append((rvec, tvec))
    except cv2.error:
        pass
    try:
        n_sol, rvecs, tvecs, _ = cv2.solvePnPGeneric(objk, n, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        cands += [(rvecs[i], tvecs[i]) for i in range(int(n_sol))]
    except cv2.error:
        pass
    if not cands:
        return None

    def _reprojection_errors(rotvec, translation, object_points, observed_pixels):
        if not (np.isfinite(rotvec).all() and np.isfinite(translation).all()):
            return np.full(len(observed_pixels), np.inf, dtype=float)
        try:
            projected, _ = cv2.projectPoints(object_points, rotvec, translation, np.eye(3), None)
        except cv2.error:
            return np.full(len(observed_pixels), np.inf, dtype=float)
        err = np.linalg.norm(projected.reshape(-1, 2) - observed_pixels, axis=1)
        return np.where(np.isfinite(err), err, np.inf)

    rvec, tvec = min(cands, key=lambda c: float(np.sqrt(np.mean(_reprojection_errors(c[0], c[1], objk, n) ** 2))))
    inl = np.ones(len(objk), bool)
    for _ in range(parameters.refinement_iterations):
        inl = _reprojection_errors(rvec, tvec, objk, n) < inlier_thresh
        if inl.sum() < 4 * min_tags // 2:
            return None
        try:
            ok, rvec, tvec = cv2.solvePnP(objk[inl], n[inl], np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            return None
        if not ok:
            return None
    if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
        return None
    R0 = cv2.Rodrigues(rvec)[0]
    t0 = np.asarray(tvec, dtype=float).reshape(3)
    if not (np.isfinite(R0).all() and np.isfinite(t0).all()):
        return None
    model = Kb4Model(*kb4)
    obj_inl = objk[inl]
    uv_inl = img[keep][inl]
    sigma = board_corner_sigma_px(uv_inl, kb4)[:, None]

    def _kb4_weighted_residual(delta: np.ndarray) -> np.ndarray:
        R_cand = Rotation.from_rotvec(delta[:3]).as_matrix() @ R0
        t_cand = t0 + delta[3:]
        pts_cam = obj_inl @ R_cand.T + t_cand
        if np.any(pts_cam[:, 2] <= 1e-4):
            return np.full(2 * len(obj_inl), 1e4, dtype=float)
        pred = model.project(pts_cam)
        res = (pred - uv_inl) / sigma
        return np.nan_to_num(res, nan=1e4, posinf=1e4, neginf=-1e4).ravel()

    sol = least_squares(_kb4_weighted_residual, np.zeros(6, dtype=float), loss="soft_l1", f_scale=2.0, max_nfev=30)
    if sol.success and np.isfinite(sol.x).all():
        R_cand = Rotation.from_rotvec(sol.x[:3]).as_matrix() @ R0
        t_cand = t0 + sol.x[3:]
        if np.all((obj_inl @ R_cand.T + t_cand)[:, 2] > 1e-4):
            R, t_vec = R_cand, t_cand
        else:
            R, t_vec = R0, t0
    else:
        R, t_vec = R0, t0
    Xc = objk @ R.T + t_vec
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-9):
        return None
    bp = Xc / norms
    ang = np.degrees(np.arccos(np.clip((bp * b[keep]).sum(1), -1, 1)))
    T_cb = np.eye(4)
    T_cb[:3, :3] = R
    T_cb[:3, 3] = t_vec
    T_bc = np.linalg.inv(T_cb)
    return {"T_bc": T_bc, "n_tags": len(ids), "n_pts": int(keep.sum()), "n_inl": int(inl.sum()),
            "reproj_deg_med": float(np.median(ang)), "reproj_deg_p95": float(np.percentile(ang, 95))}


def _solve_kept_poses(found: dict, kb4: Kb4, grid: dict, parameters: parameter_models.BoardParameters) -> list[tuple[int, dict]]:
    min_tags_keep = parameters.minimum_reference_tags
    pts3d = grid_points_3d(grid)
    kept: list[tuple[int, dict]] = []
    for k in sorted(found["dets"]):
        r = pnp_from_detections(found["dets"][k], kb4, pts3d, parameters=parameters)
        if r is None or r["n_tags"] < min_tags_keep:
            continue
        kept.append((k, r))
    return kept


def board_reference(found: dict, kb4: Kb4, grid: dict, *, parameters: parameter_models.BoardParameters | None = None) -> dict:
    """PnP camera pose for every frame of `found` (raw board detections) with at least `min_tags_keep` decoded tags (PnP itself
    runs with minimum_pnp_tags and the pose is kept or dropped afterwards).
    Returns {"idx": frame indices, "p": Nx3 camera positions in the board frame, "reproj_deg_med": ..., "n_frames": total}."""
    parameters = parameters or config.load("calibration").values.board
    kept = _solve_kept_poses(found, kb4, grid, parameters)
    idx = [k for k, _ in kept]
    pos = [r["T_bc"][:3, 3] for _, r in kept]
    rep = [r["reproj_deg_med"] for _, r in kept]
    return {"idx": np.array(idx, int), "p": np.array(pos, float).reshape(-1, 3), "reproj_deg_med": rep, "n_frames": found["n_frames"],
            "video_time_s": np.asarray(found["video_time_s"])[idx]}


def corners_reaching_directions(uv: np.ndarray, radii: np.ndarray, reach_threshold: float) -> set[str]:
    """Return all cardinal sectors ('right', 'left', 'down', 'up') reached by any corner with r >= reach_threshold."""
    mask = radii >= reach_threshold
    if not np.any(mask):
        return set()
    dx = uv[mask, 0]
    dy = uv[mask, 1]
    horiz = np.abs(dx) >= np.abs(dy)
    reached: set[str] = set()
    if np.any(horiz & (dx > 0)):
        reached.add("right")
    if np.any(horiz & (dx < 0)):
        reached.add("left")
    if np.any((~horiz) & (dy > 0)):
        reached.add("down")
    if np.any((~horiz) & (dy < 0)):
        reached.add("up")
    return reached


def fov_band_reprojection(
    found: dict,
    kb4: Kb4,
    grid: dict,
    *,
    parameters: parameter_models.BoardParameters | None = None,
    solved_poses: list[tuple[int, dict]] | None = None,
) -> list[dict]:
    """Per-FOV-band pixel reprojection RMS across solved board poses on `found`."""
    parameters = parameters or config.load("calibration").values.board
    kept = solved_poses if solved_poses is not None else _solve_kept_poses(found, kb4, grid, parameters)
    pts3d = grid_points_3d(grid)
    model = Kb4Model(*kb4)
    all_theta_deg: list[np.ndarray] = []
    all_err_sq: list[np.ndarray] = []
    for k, r in kept:
        dets = found["dets"][k]
        ids = [i for i in dets if i in pts3d]
        obj = np.concatenate([pts3d[i] for i in ids], 0)
        uv = np.concatenate([dets[i] for i in ids], 0)
        T_cb = np.linalg.inv(r["T_bc"])
        pts_cam = obj @ T_cb[:3, :3].T + T_cb[:3, 3]
        valid = np.isfinite(pts_cam).all(axis=1) & (pts_cam[:, 2] > 1e-4)
        if not np.any(valid):
            continue
        pred = model.project(pts_cam[valid])
        diff = pred - uv[valid]
        finite = np.isfinite(diff).all(axis=1)
        if not np.any(finite):
            continue
        pts_v = pts_cam[valid][finite]
        theta_deg = np.degrees(np.arctan2(np.hypot(pts_v[:, 0], pts_v[:, 1]), pts_v[:, 2]))
        err_sq = np.sum(diff[finite] ** 2, axis=1)
        all_theta_deg.append(theta_deg)
        all_err_sq.append(err_sq)
    thetas = np.concatenate(all_theta_deg) if all_theta_deg else np.empty(0, dtype=float)
    sq_errs = np.concatenate(all_err_sq) if all_err_sq else np.empty(0, dtype=float)
    bands: list[dict] = []
    for lo, hi in FOV_BANDS_DEG:
        mask = (thetas >= lo) & (thetas < hi)
        count = int(np.count_nonzero(mask))
        bands.append({
            "lo_deg": float(lo),
            "hi_deg": float(hi),
            "corners": count,
            "rms_px": round(float(np.sqrt(np.mean(sq_errs[mask]))), 3) if count else None,
            "p95_px": round(float(np.sqrt(np.percentile(sq_errs[mask], 95))), 3) if count else None,
        })
    return bands


def measure_board_coverage(found: dict, kb4: Kb4, grid: dict, *, parameters: parameter_models.BoardParameters | None = None) -> dict:
    """How well a recording shows the board (found = raw board detections).

    Every radius is r = corner distance from the principal point / coverage_radius_px.  Per frame the farthest corner
    determines ``reach_radius_percentile`` (the ``coverage_percentile``-th percentile of per-frame maxima), while
    ``frames_reaching_by_direction`` counts frames that have at least one corner with r >= ``coverage_reach`` in each
    cardinal image sector. Both parameter values are stored next to the metrics. Also returns the share of sampled
    frames with a board pose, the camera-to-board distance range, and per-FOV-band pixel reprojection RMS."""
    parameters = parameters or config.load("calibration").values.board
    kept = _solve_kept_poses(found, kb4, grid, parameters)
    pos = np.array([r["T_bc"][:3, 3] for _, r in kept], float).reshape(-1, 3)
    bands = fov_band_reprojection(found, kb4, grid, parameters=parameters, solved_poses=kept)
    n = len(found["dets"])
    dist = np.linalg.norm(pos, axis=1) if len(kept) else np.array([])
    reach, by_dir = [], {"right": 0, "left": 0, "down": 0, "up": 0}
    for dets in found["dets"].values():
        if not dets:
            continue
        uv = np.concatenate(list(dets.values()), 0) - np.array(kb4.principal_point)
        r = np.linalg.norm(uv, axis=1) / COVERAGE_RADIUS_PX
        i = int(np.argmax(r))
        reach.append(float(r[i]))
        for direction in corners_reaching_directions(uv, r, parameters.coverage_reach):
            by_dir[direction] += 1
    return {"frames_sampled": n, "frames_with_board_pose": len(kept),
            "board_pose_fraction": round(len(kept) / max(1, n), 3),
            "reach_radius_percentile": round(float(np.percentile(reach, parameters.coverage_percentile)), 3) if reach else 0.0,
            "coverage_percentile": parameters.coverage_percentile,
            "coverage_radius_px": COVERAGE_RADIUS_PX,
            "frames_reaching_by_direction": by_dir, "coverage_reach_threshold": parameters.coverage_reach,
            "directions_reached": int(sum(v >= parameters.minimum_direction_frames for v in by_dir.values())),
            "board_distance_m": [round(float(dist.min()), 2), round(float(dist.max()), 2)] if len(dist) else None,
            "reprojection_by_fov_band": bands}
