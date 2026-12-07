"""夹爪原片 ROI 和单帧标签检测，保留角点及歧义。"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import lcm
from typing import Literal

import av
import numpy as np

from umi.config import reconstruction
from umi.core.frame import SRC_H, SRC_W, validate_roi

# Each side has six 12-pixel cells, surrounded by a six-pixel margin.
UNIT_SQUARE = np.float32([[6, 6], [77, 6], [77, 77], [6, 77]])


def normalize_corners(patch):
    import cv2

    patch = patch.astype(np.float32)
    detail = patch - cv2.GaussianBlur(patch, (0, 0), 6)
    return detail / (cv2.GaussianBlur(abs(detail), (0, 0), 6) + 4)


def _cell_values(patch):
    cells = patch[6:78, 6:78].reshape(6, 12, 6, 12)[:, 3:9, :, 3:9]
    return np.median(cells, axis=(1, 3))


def reads_tag_code(patch, grid, *, local_contrast=False):
    import cv2

    intensity = _cell_values(patch)
    if np.median(intensity[grid]) - np.median(intensity[~grid]) < 10:
        return False
    levels = intensity.round().astype(np.uint8)
    threshold, _ = cv2.threshold(levels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.array_equal(levels > threshold, grid):
        return True
    if not local_contrast:
        return False
    # A shadow can split white cells into two brightness groups. Re-read
    # the same raw patch with its slowly varying illumination removed.
    levels = cv2.normalize(_cell_values(normalize_corners(patch)), None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    threshold, _ = cv2.threshold(levels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.array_equal(levels > threshold, grid):
        return True
    # Both side borders are black in every row. Estimate the illumination from
    # those cells alone, then require every bit to agree on the corrected native patch.
    weight = np.linspace(0., 1., intensity.shape[1])
    corrected = intensity - (intensity[:, :1] * (1. - weight) + intensity[:, -1:] * weight)
    return bool(corrected[grid].min() - corrected[~grid].max() >= 6.)


def rectify_quad(gray, corners):
    import cv2

    transform = cv2.getPerspectiveTransform(UNIT_SQUARE, np.float32(corners))
    patch = cv2.warpPerspective(gray, transform, (84, 84), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return patch, transform


def tag_grids():
    import cv2

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return tuple(cv2.aruco.generateImageMarker(dictionary, tag, 72)[6::12, 6::12] for tag in (0, 1))


def refine_tag_border(gray, corners):
    """Locate all four dark outer edges in the original image, allowing inward snap from outer sticker borders."""
    import cv2

    if not np.isfinite(corners).all() or cv2.contourArea(corners, oriented=True) <= 0:
        return corners
    fractions = np.linspace(.18, .82, 13, dtype=np.float32)
    offsets = np.linspace(-5., 12., 35, dtype=np.float32)
    lines = []
    for first, last in zip(corners, np.roll(corners, -1, axis=0)):
        direction = last - first
        length = np.linalg.norm(direction)
        if length < 8.:
            return corners
        inward = np.array([-direction[1], direction[0]], np.float32) / length
        points = first + fractions[:, None] * direction
        samples = points[:, None] + offsets[None, :, None] * inward
        if np.any(samples < 0) or np.any(samples >= np.array(gray.shape[::-1]) - 1):
            return corners
        intensity = cv2.remap(gray, samples[:, :, 0], samples[:, :, 1], cv2.INTER_LINEAR)
        gradient = intensity[:, :-4] - intensity[:, 4:]
        peak = np.argmax(gradient, axis=1)
        strength = gradient[np.arange(len(fractions)), peak]
        supported = (strength >= 8.) & (peak > 0) & (peak < gradient.shape[1] - 1)
        if np.count_nonzero(supported) < 7:
            return corners
        shifts = offsets[2:-2][peak]
        supported &= np.abs(shifts - np.median(shifts[supported])) <= 1.5
        if np.count_nonzero(supported) < 7 or np.ptp(fractions[supported]) < .32:
            return corners
        edge = points[supported] + shifts[supported, None] * inward
        vx, vy, x, y = cv2.fitLine(edge, cv2.DIST_HUBER, 0, .01, .01).ravel()
        normal = np.array([-vy, vx])
        lines.append((normal, float(normal @ [x, y])))
    refined = []
    for (before, d0), (after, d1) in zip([lines[-1], *lines[:-1]], lines):
        system = np.stack((before, after))
        if abs(np.linalg.det(system)) < .15:
            return corners
        refined.append(np.linalg.solve(system, [d0, d1]))
    refined = np.asarray(refined, dtype=np.float32)
    if (not cv2.isContourConvex(refined) or np.any(refined < 0)
            or np.any(refined >= gray.shape[::-1]) or np.max(np.linalg.norm(refined - corners, axis=1)) > 14.):
        return corners
    return refined


@dataclass(frozen=True)
class FrameDetection:
    corners: tuple[np.ndarray, ...]
    ids: np.ndarray | None
    centres: dict[int, np.ndarray]

    @classmethod
    def from_target_corners(cls, corners: np.ndarray) -> FrameDetection:
        tags = np.flatnonzero(np.isfinite(corners).all(axis=(1, 2)))
        polygons = tuple(corners[tag][None] for tag in tags)
        centres = {int(tag): corners[tag].mean(axis=0) for tag in tags}
        return cls(polygons, tags[:, None], centres)

    @property
    def distance_px(self) -> float:
        return float(np.linalg.norm(self.centres[0] - self.centres[1])) if len(self.centres) == 2 else float('nan')

    @property
    def has_duplicate_targets(self) -> bool:
        marker_ids = [] if self.ids is None else self.ids.flatten().tolist()
        return any(marker_ids.count(tag) > 1 for tag in (0, 1))

    def target_corners(self) -> np.ndarray:
        corners = np.full((2, 4, 2), np.nan, dtype=np.float32)
        if self.ids is not None:
            for polygon, tag in zip(self.corners, self.ids.flatten()):
                if tag in self.centres:
                    corners[int(tag)] = polygon[0]
        return corners

    def translated(self, origin: tuple[int, int]) -> FrameDetection:
        offset = np.asarray(origin, dtype=np.float32)
        return FrameDetection(tuple(polygon + offset for polygon in self.corners), self.ids,
                              {tag: centre + offset for tag, centre in self.centres.items()})


class MarkerDetector:
    """自动收敛到夹爪标签活动区域，逐帧解码并定期全图重定位。"""

    def __init__(self, roi: tuple[int, int, int, int] | None = None, *, fast: bool = False,
                 contrast: float = 1., candidate_limit: int | None = None,
                 full_search_interval: int | None = None,
                 inner_black_border: bool = False) -> None:
        import cv2

        if not np.isfinite(contrast) or contrast < 1:
            raise ValueError('--contrast 必须是大于或等于 1 的有限数值')
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        parameters = cv2.aruco.DetectorParameters()
        parameters.adaptiveThreshWinSizeMax = 53
        if fast:
            # 小标签使用更密的局部阈值窗口；在解码网格内采样，避免先模糊源图格子边界。
            parameters.adaptiveThreshWinSizeMin = 7
            parameters.adaptiveThreshWinSizeMax = 23
            parameters.adaptiveThreshWinSizeStep = 4
            parameters.perspectiveRemovePixelPerCell = 8
            parameters.perspectiveRemoveIgnoredMarginPerCell = .25
        parameters.minMarkerPerimeterRate = 0.005
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._primary = cv2.aruco.ArucoDetector(dictionary, parameters)
        # 较低常量保留暗格子的边缘；快速模式跳过易产生噪声候选的 3 像素窗口。
        parameters.adaptiveThreshConstant = 2 if fast else 3
        self._recovery = cv2.aruco.ArucoDetector(dictionary, parameters)
        self._inner_black_border = inner_black_border
        self._apriltag = None
        if inner_black_border:
            apriltag_params = cv2.aruco.DetectorParameters()
            apriltag_params.minMarkerPerimeterRate = 0.005
            apriltag_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
            self._apriltag = cv2.aruco.ArucoDetector(dictionary, apriltag_params)
        self._search_bounds: tuple[int, int, int, int] | None = None
        self._frames_seen = 0
        self._frame_shape: tuple[int, int] | None = None
        self._fixed_roi = tuple(roi) if roi is not None else None
        self._fast = fast
        self._contrast = contrast
        detection_defaults = reconstruction.gripper_tag_detection_defaults()
        self._candidate_limit = candidate_limit if candidate_limit is not None else detection_defaults['candidate_limit']
        self._full_search_interval = (
            full_search_interval if full_search_interval is not None else detection_defaults['full_search_interval']
        )

    def detect(self, gray: np.ndarray) -> FrameDetection:
        if self._frame_shape != gray.shape:
            self._search_bounds = validate_roi(self._fixed_roi, gray.shape) if self._fixed_roi is not None else None
            self._frames_seen = 0
            self._frame_shape = gray.shape
        search_full_frame = self._search_bounds is None or (self._fixed_roi is None
                                                           and self._frames_seen % self._full_search_interval == 0)
        self._frames_seen += 1
        if search_full_frame:
            detected = self._detect_region(gray)
        else:
            left, top, right, bottom = self._search_bounds
            cropped = self._detect_region(gray[top:bottom, left:right])
            detected = cropped.translated((left, top))
        if self._fixed_roi is None and np.isfinite(detected.distance_px):
            self._expand_search_bounds(gray.shape, detected)
        return detected

    def _expand_search_bounds(self, shape: tuple[int, int], detected: FrameDetection) -> None:
        polygons = [polygon[0] for polygon, tag in zip(detected.corners, detected.ids.flatten()) if tag in (0, 1)]
        vertices = np.concatenate(polygons)
        marker_short_sides = [np.linalg.norm(np.roll(polygon, 1, axis=0) - polygon, axis=1).min()
                              for polygon in polygons]
        padding = max(96, int(np.ceil(max(marker_short_sides) * 4)))
        minimum, maximum = np.floor(vertices.min(axis=0)).astype(int), np.ceil(vertices.max(axis=0)).astype(int)
        bounds = (max(0, int(minimum[0]) - padding), max(0, int(minimum[1]) - padding),
                  min(shape[1], int(maximum[0]) + padding + 1), min(shape[0], int(maximum[1]) + padding + 1))
        if self._search_bounds is not None:
            left, top, right, bottom = self._search_bounds
            bounds = (min(left, bounds[0]), min(top, bounds[1]), max(right, bounds[2]), max(bottom, bounds[3]))
        self._search_bounds = bounds

    def _detect_region(self, gray: np.ndarray) -> FrameDetection:
        if not self._inner_black_border:
            return self._detect_aruco_region(gray)

        import cv2

        if self._contrast > 1:
            gray = cv2.convertScaleAbs(gray, alpha=self._contrast)
        if self._fast:
            minimum_perimeter = 24. if self._contrast > 1 else .005 * SRC_H
            minimum_rate = minimum_perimeter / max(gray.shape)
            parameters = self._apriltag.getDetectorParameters()
            if parameters.minMarkerPerimeterRate != minimum_rate:
                parameters.minMarkerPerimeterRate = minimum_rate
                self._apriltag.setDetectorParameters(parameters)

        corners, ids, _ = self._apriltag.detectMarkers(gray)
        apriltag_polygons = list(corners)
        apriltag_ids = [] if ids is None else ids.flatten().tolist()
        apriltag_centres = {}
        for tag in (0, 1):
            matches = [index for index, marker_id in enumerate(apriltag_ids) if marker_id == tag]
            if len(matches) == 1:
                apriltag_centres[tag] = apriltag_polygons[matches[0]][0].mean(axis=0)
        apriltag_det = FrameDetection(
            tuple(apriltag_polygons),
            np.asarray(apriltag_ids, dtype=np.int32).reshape(-1, 1) if apriltag_ids else None,
            apriltag_centres,
        )
        if apriltag_det.has_duplicate_targets or np.isfinite(apriltag_det.distance_px):
            return apriltag_det

        aruco_det = self._detect_aruco_region(gray, scale_contrast=False)
        if aruco_det.has_duplicate_targets:
            return aruco_det
        reconciled = reconcile_detections(apriltag_det, aruco_det)
        if apriltag_det.centres and aruco_det.centres and not reconciled.centres:
            return reconciled

        merged_polygons = []
        merged_ids = []
        merged_centres = {}
        apriltag_corners = apriltag_det.target_corners()
        aruco_corners = aruco_det.target_corners()
        missing_tags = [tag for tag in (0, 1) if not np.isfinite(apriltag_corners[tag]).all() and np.isfinite(aruco_corners[tag]).all()]
        edge_image = cv2.GaussianBlur(gray, (3, 3), 0.65).astype(np.float32) if missing_tags else None
        grids = tuple(cells > 0 for cells in tag_grids()) if missing_tags else None

        for tag in (0, 1):
            if np.isfinite(apriltag_corners[tag]).all():
                chosen = apriltag_corners[tag]
            elif np.isfinite(aruco_corners[tag]).all():
                snapped = refine_tag_border(edge_image, aruco_corners[tag])
                chosen = snapped if reads_tag_code(rectify_quad(gray, snapped)[0], grids[tag], local_contrast=True) else aruco_corners[tag]
            else:
                continue
            merged_polygons.append(chosen[None])
            merged_ids.append(tag)
            merged_centres[tag] = chosen.mean(axis=0)
        detected_ids = np.asarray(merged_ids, dtype=np.int32).reshape(-1, 1) if merged_ids else None
        return FrameDetection(tuple(merged_polygons), detected_ids, merged_centres)

    def _detect_aruco_region(self, gray: np.ndarray, *, scale_contrast: bool = True) -> FrameDetection:
        import cv2

        if scale_contrast and self._contrast > 1:
            gray = cv2.convertScaleAbs(gray, alpha=self._contrast)
        if self._fast:
            # 裁剪后使用像素周长门限；增强时提高门限，避免放大的微小噪声进入解码。
            minimum_perimeter = 24. if self._contrast > 1 else .005 * SRC_H
            minimum_rate = minimum_perimeter / max(gray.shape)
            for detector in (self._primary, self._recovery):
                parameters = detector.getDetectorParameters()
                if parameters.minMarkerPerimeterRate != minimum_rate:
                    parameters.minMarkerPerimeterRate = minimum_rate
                    detector.setDetectorParameters(parameters)
        corners, ids, rejected = self._primary.detectMarkers(gray)
        polygons = list(corners)
        marker_ids = [] if ids is None else ids.flatten().tolist()
        missing_ids = {0, 1} - set(marker_ids)
        if missing_ids:
            # 快速补检增强更宽范围的局部对比度，保留暗标签内部格子的区别。
            blur_sigma = 2 if self._fast else 1
            sharpened = cv2.addWeighted(gray, 2, cv2.GaussianBlur(gray, (0, 0), blur_sigma), -1, 0)
            recovered_corners, recovered_ids, recovered_rejected = self._recovery.detectMarkers(sharpened)
            if recovered_ids is not None:
                for polygon, tag in zip(recovered_corners, recovered_ids.flatten()):
                    if tag in missing_ids and not any(_same_marker(polygon, previous) for previous in polygons):
                        polygons.append(polygon)
                        marker_ids.append(int(tag))
            if not self._fast:
                missing_ids.difference_update(marker_ids)
                if missing_ids:
                    for polygon, tag in self._recover_candidates(gray, (*rejected, *recovered_rejected), missing_ids):
                        if not any(_same_marker(polygon, previous) for previous in polygons):
                            polygons.append(polygon)
                            marker_ids.append(tag)
        detected_ids = np.asarray(marker_ids, dtype=np.int32).reshape(-1, 1) if marker_ids else None
        centres = {}
        for tag in (0, 1):
            matches = [index for index, marker_id in enumerate(marker_ids) if marker_id == tag]
            if len(matches) == 1:
                centres[tag] = polygons[matches[0]][0].mean(axis=0)
        return FrameDetection(tuple(polygons), detected_ids, centres)

    def _recover_candidates(self, gray: np.ndarray, rejected: Iterable[np.ndarray],
                            missing_ids: set[int]) -> Iterator[tuple[np.ndarray, int]]:
        import cv2

        for left, top, width, height in _candidate_regions(rejected, limit=self._candidate_limit):
            padding = max(width, height) // 2 + 4
            crop_left, crop_top = max(0, left - padding), max(0, top - padding)
            crop = gray[crop_top:min(gray.shape[0], top + height + padding),
                        crop_left:min(gray.shape[1], left + width + padding)]
            for scale, sharpen in ((2, False), (3, False), (3, True)):
                processed = crop
                if sharpen:
                    processed = cv2.addWeighted(crop, 2, cv2.GaussianBlur(crop, (0, 0), 1), -1, 0)
                enlarged = cv2.resize(processed, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                corners, ids, _ = self._recovery.detectMarkers(enlarged)
                recovered = False
                if ids is None:
                    continue
                for polygon, tag in zip(corners, ids.flatten()):
                    if tag not in missing_ids:
                        continue
                    native = (polygon + .5) / scale - .5 + np.array([crop_left, crop_top], dtype=np.float32)
                    centre_x, centre_y = native[0].mean(axis=0)
                    if left - 2 <= centre_x <= left + width + 2 and top - 2 <= centre_y <= top + height + 2:
                        yield native, int(tag)
                        recovered = True
                if recovered:
                    break


def reconcile_detections(quick: FrameDetection, complete: FrameDetection) -> FrameDetection:
    """不同检测轮次的同 ID 位置冲突或同一标签被赋予不同 ID 时，保留歧义。"""
    if quick.has_duplicate_targets:
        return quick
    quick_ids = [] if quick.ids is None else quick.ids.flatten().tolist()
    complete_ids = [] if complete.ids is None else complete.ids.flatten().tolist()
    for polygon, tag in zip(quick.corners, quick_ids):
        if tag not in (0, 1):
            continue
        for other, other_tag in zip(complete.corners, complete_ids):
            if other_tag in (0, 1) and ((tag == other_tag) != _same_marker(polygon, other)):
                return FrameDetection(complete.corners, complete.ids, {})
    return complete


def _same_marker(first: np.ndarray, second: np.ndarray) -> bool:
    """识别同一物理标签，避免重复补入或给已有标签分配另一个 ID。"""
    separation = np.linalg.norm(first[0].mean(axis=0) - second[0].mean(axis=0))
    shortest_edge = min(float(np.linalg.norm(np.roll(polygon[0], 1, axis=0) - polygon[0], axis=1).min())
                        for polygon in (first, second))
    return bool(separation < shortest_edge * .5)


def _candidate_regions(rejected: Iterable[np.ndarray], *, limit: int = 96) -> list[tuple[int, int, int, int]]:
    """合并嵌套候选并限制补检开销；不硬编码夹爪在画面中的位置。"""
    import cv2

    boxes = []
    for polygon in rejected:
        left, top, width, height = cv2.boundingRect(polygon)
        if min(width, height) >= 8 and max(width, height) <= 200 and min(width, height) >= max(width, height) * .2:
            boxes.append((left, top, width, height))
    selected = []
    for left, top, width, height in sorted(boxes, key=lambda box: box[2] * box[3], reverse=True):
        centre = np.array([left + width / 2, top + height / 2])
        if any(np.linalg.norm(centre - np.array([other_left + other_width / 2, other_top + other_height / 2]))
               < max(width, height) * .4 for other_left, other_top, other_width, other_height in selected):
            continue
        selected.append((left, top, width, height))
        if len(selected) == limit:
            break
    return selected


def _crop_gray_uncached(frame: av.VideoFrame, roi: tuple[int, int, int, int],
                        converter: av.video.reformatter.VideoReformatter) -> np.ndarray:
    """直接裁剪源像素平面；对齐色度采样后转换，最后恢复精确 ROI 边界。"""
    left, top, right, bottom = roi
    left, right = left + SRC_W // 2, right + SRC_W // 2
    components = frame.format.components
    alignment_x = max(frame.width // component.width for component in components)
    alignment_y = max(frame.height // component.height for component in components)
    if any(component.bits > 8 for component in components):
        # 高位深转 8 位使用周期抖动；保留原图中的 8×8 相位，避免裁剪造成 1 灰度级差异。
        alignment_x, alignment_y = lcm(alignment_x, 8), lcm(alignment_y, 8)
    aligned_left, aligned_top = left // alignment_x * alignment_x, top // alignment_y * alignment_y
    aligned_right = (right + alignment_x - 1) // alignment_x * alignment_x
    aligned_bottom = (bottom + alignment_y - 1) // alignment_y * alignment_y
    if frame.format.name == 'nv12' and getattr(frame, 'color_range', 0) == 2:
        cropped = av.VideoFrame(aligned_right - aligned_left, aligned_bottom - aligned_top, 'yuvj420p')
        source = frame.planes[0]
        target = cropped.planes[0]
        source_pixels = np.ndarray((source.height, source.width), np.uint8, buffer=source, strides=(source.line_size, 1))
        target_pixels = np.ndarray((target.height, target.width), np.uint8, buffer=target, strides=(target.line_size, 1))
        target_pixels[:] = source_pixels[aligned_top:aligned_top + target.height, aligned_left:aligned_left + target.width]
        for chroma in (cropped.planes[1], cropped.planes[2]):
            np.ndarray((chroma.height, chroma.line_size), np.uint8, buffer=chroma).fill(128)
        gray = converter.reformat(cropped, format='gray', threads=1).to_ndarray()
        return gray[top - aligned_top:bottom - aligned_top, left - aligned_left:right - aligned_left]
    cropped = av.VideoFrame(aligned_right - aligned_left, aligned_bottom - aligned_top, frame.format.name)
    cropped.colorspace, cropped.color_range = frame.colorspace, frame.color_range
    for index, (source, target) in enumerate(zip(frame.planes, cropped.planes)):
        if len(frame.planes) == 1:
            if frame.format.padded_bits_per_pixel % 8:
                raise ValueError(f'标签 ROI 不支持位打包像素格式：{frame.format.name}')
            sample_bytes = frame.format.padded_bits_per_pixel // 8
        else:
            sample_bytes = sum((component.bits + 7) // 8 for component in components if component.plane == index)
        if not sample_bytes:
            raise ValueError(f'标签 ROI 不支持该像素平面格式：{frame.format.name}')
        source_pixels = np.ndarray((source.height, source.width * sample_bytes), np.uint8,
                                   buffer=source, strides=(source.line_size, 1))
        target_pixels = np.ndarray((target.height, target.width * sample_bytes), np.uint8,
                                   buffer=target, strides=(target.line_size, 1))
        source_left = aligned_left * source.width // frame.width * sample_bytes
        source_top = aligned_top * source.height // frame.height
        target_pixels[:] = source_pixels[source_top:source_top + target.height,
                                         source_left:source_left + target.width * sample_bytes]
    gray = converter.reformat(cropped, format='gray', threads=1).to_ndarray()
    return gray[top - aligned_top:bottom - aligned_top, left - aligned_left:right - aligned_left]


def crop_gray(frame: av.VideoFrame, roi: tuple[int, int, int, int],
              converter: av.video.reformatter.VideoReformatter) -> np.ndarray:
    cached = getattr(frame, 'crop_gray', None)
    if cached is not None:
        return cached(roi, converter, _crop_gray_uncached)
    return _crop_gray_uncached(frame, roi, converter)


class FrameDetector:
    """在原始工作镜头半幅的 ROI 内检测，输出同一半幅的原始像素坐标。"""

    def __init__(self, roi: tuple[int, int, int, int], *, mode: Literal['full', 'fast'] = 'full',
                 contrast: float = 1., candidate_limit: int | None = None,
                 full_search_interval: int | None = None,
                 inner_black_border: bool = False):
        self.roi = validate_roi(roi)
        # 传给 MarkerDetector 的画面已经按 self.roi 裁切，保持 roi=None 以在局部 ROI 内自动收敛搜索框。
        self.detector = MarkerDetector(None, fast=mode == 'fast', contrast=contrast,
                                       candidate_limit=candidate_limit,
                                       full_search_interval=full_search_interval,
                                       inner_black_border=inner_black_border)
        self.converter = av.video.reformatter.VideoReformatter()

    def detect_gray(self, gray: np.ndarray) -> FrameDetection:
        return self.detector.detect(gray).translated(self.roi[:2])

    def detect(self, frame: av.VideoFrame) -> FrameDetection:
        gray = crop_gray(frame, self.roi, self.converter)
        return self.detect_gray(gray)


def identity(*, full_search_interval: int | None = None, candidate_limit: int | None = None,
             recovery_candidate_limit: int | None = None, recovery_batch_size: int | None = None) -> dict:
    """检测缓存的数据输入：检测设置与源画面几何；不含代码或依赖版本。"""
    parameters = dict(reconstruction.gripper_tag_detection_defaults())
    roi = parameters.pop('roi_px')
    overrides = {
        'full_search_interval': full_search_interval,
        'candidate_limit': candidate_limit,
        'recovery_candidate_limit': recovery_candidate_limit,
        'recovery_batch_size': recovery_batch_size,
    }
    for key, value in overrides.items():
        if value is not None:
            parameters[key] = value
    return dict(settings=parameters, source_size=[SRC_W, SRC_H], lens_half='right', default_roi_px=list(roi))


def distance_detector_identity(*, full_search_interval: int | None = None, candidate_limit: int | None = None,
                               recovery_candidate_limit: int | None = None, recovery_batch_size: int | None = None) -> dict:
    """3D 中心距专用检测身份：在原配置之上隔离内黑框检测策略。"""
    return dict(
        identity(
            full_search_interval=full_search_interval,
            candidate_limit=candidate_limit,
            recovery_candidate_limit=recovery_candidate_limit,
            recovery_batch_size=recovery_batch_size,
        ),
        border_mode='inner_black_v1',
    )
