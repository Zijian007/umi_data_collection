"""Shared synthetic builders for poster_vio split test modules."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from umi.reconstruction.backends.poster_vio.models import PosterVioObservation
from umi.reconstruction.backends.poster_vio.observations.selection import select_tag_observations
from umi.reconstruction.backends.poster_vio.solve import solve_joint_poster_imu as solve_prepared
from umi.reconstruction.backends.poster_vio.task import _replay_arms


def solve_joint_poster_imu(problem, arms, seed, **options):
    arms = _replay_arms(problem, arms)
    problem = replace(problem, observations=tuple(arm.observation for arm in arms))
    return solve_prepared(problem, arms, seed, **options)


def selected_tag_frames(detections, board, measured, parameters):
    ids, points, pixels, times = select_tag_observations(detections, board, measured['cam_time_offset_ns'], parameters)
    frame_times, indices = np.unique(times, return_inverse=True)
    return frame_times, indices, ids, points, pixels, times


def observation(arm: str) -> PosterVioObservation:
    return PosterVioObservation(
        arm,
        np.array([0., .1]),
        np.array([12, 12]),
        np.zeros((2, 4, 2)),
    )
