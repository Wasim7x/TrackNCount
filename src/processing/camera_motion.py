"""Camera ego-motion compensation.

The demo footage is hand-held: the scene drifts ~110 px vertically over 20 s. Without
compensation that drift would be added to every object and belt displacement and would move
the counting line and calibration relative to the belt.

Each frame, Shi-Tomasi corners are detected on *static* scenery (outside the dilated belt ROI
and outside detected objects) of the previous frame, tracked into the current frame with
pyramidal Lucas-Kanade and a 4-DoF similarity transform is fitted with RANSAC. Transforms are
chained into ``ref_to_cur`` which maps reference-frame (first frame) coordinates into the
current frame; its inverse stabilises current measurements.
"""

from __future__ import annotations

import cv2
import numpy as np

from config.settings import CameraMotionConfig
from src.utils.geometry import PolygonROI, apply_homogeneous, boxes_mask
from src.utils.logger import get_logger

log = get_logger(__name__)

_LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


class CameraMotionEstimator:
    """Estimates the accumulated camera motion relative to the reference frame.

    Args:
        config: Camera-motion settings.
        belt_roi: Moving belt region (reference coordinates) excluded from static features.
        scale: Scale of the grayscale images passed to :meth:`update` relative to full resolution.
    """

    def __init__(self, config: CameraMotionConfig, belt_roi: PolygonROI | None = None, scale: float = 0.5) -> None:
        self.config = config
        self.belt_roi = belt_roi
        self.scale = scale
        self.reset()

    def reset(self) -> None:
        """Restart with the next frame as the reference frame."""
        self._ref_to_cur = np.eye(3)
        self._cur_to_ref = np.eye(3)
        self._prev_gray: np.ndarray | None = None
        self._points: np.ndarray | None = None
        self._frames_since_detect = 0
        self.last_inliers = 0
        self.reliable = True
        self.failures = 0

    # ------------------------------------------------------------------ transforms
    @property
    def ref_to_cur(self) -> np.ndarray:
        """3x3 matrix mapping reference-frame points into the current frame."""
        return self._ref_to_cur

    @property
    def cur_to_ref(self) -> np.ndarray:
        """3x3 matrix mapping current-frame points into the reference frame."""
        return self._cur_to_ref

    def to_reference(self, points: np.ndarray) -> np.ndarray:
        """Stabilise current-frame points (``(N, 2)``) into reference coordinates."""
        return apply_homogeneous(self._cur_to_ref, points)

    def to_current(self, points: np.ndarray) -> np.ndarray:
        """Map reference-frame points into the current frame (for drawing / masks)."""
        return apply_homogeneous(self._ref_to_cur, points)

    @property
    def offset(self) -> tuple[float, float]:
        """Translation component of the accumulated motion (px, full resolution)."""
        return float(self._ref_to_cur[0, 2]), float(self._ref_to_cur[1, 2])

    # ------------------------------------------------------------------ estimation
    def static_mask(self, shape: tuple[int, int], boxes: np.ndarray | None) -> np.ndarray:
        """Mask (uint8, 255 = usable) of static scenery at the working scale."""
        mask = np.full(shape[:2], 255, dtype=np.uint8)
        if self.belt_roi is not None:
            belt = self.belt_roi.mask(shape, self.to_current, scale=self.scale,
                                      dilate=int(self.config.roi_margin * self.scale))
            mask[belt > 0] = 0
        if boxes is not None and len(boxes):
            mask[boxes_mask(shape, boxes, self.scale, self.config.box_margin) > 0] = 0
        return mask

    def update(self, gray: np.ndarray, boxes: np.ndarray | None = None) -> np.ndarray:
        """Process the next grayscale frame (at ``scale``) and return ``ref_to_cur``.

        Args:
            gray: Grayscale image at the working scale.
            boxes: ``(N, 4)`` object boxes in full-resolution pixels (current or previous frame).
        """
        if not self.config.enabled:
            return self._ref_to_cur
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            self._points = None
            return self._ref_to_cur

        mask = self.static_mask(gray.shape, boxes)
        step, tracked = self._estimate_step(self._prev_gray, gray, mask)
        self._prev_gray = gray
        self._frames_since_detect += 1
        if step is None:
            self.reliable = False
            self.failures += 1
            self._points = None
            return self._ref_to_cur
        self.reliable = True
        self._ref_to_cur = step @ self._ref_to_cur
        self._cur_to_ref = np.linalg.inv(self._ref_to_cur)
        self._points = self._keep_static(tracked, mask)
        return self._ref_to_cur

    def _keep_static(self, points: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
        """Inlier features that are still inside the static mask (re-used next frame)."""
        if points is None or len(points) == 0:
            return None
        h, w = mask.shape
        xy = np.round(points).astype(int)
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        xy, points = xy[inside], points[inside]
        keep = mask[xy[:, 1], xy[:, 0]] > 0
        return points[keep].reshape(-1, 1, 2).astype(np.float32)

    def _features(self, prev: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
        """Re-use tracked features; re-detect when they thin out or periodically."""
        cfg = self.config
        n = 0 if self._points is None else len(self._points)
        if n >= 0.6 * cfg.max_features and self._frames_since_detect < cfg.redetect_interval:
            return self._points
        self._frames_since_detect = 0
        return cv2.goodFeaturesToTrack(prev, cfg.max_features, cfg.quality_level,
                                       max(1, int(cfg.min_distance * self.scale)), mask=mask)

    def _estimate_step(self, prev: np.ndarray, cur: np.ndarray,
                       mask: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Full-resolution 3x3 similarity prev -> cur (``None`` if unreliable) and inlier points in ``cur``."""
        cfg = self.config
        p0 = self._features(prev, mask)
        if p0 is None or len(p0) < cfg.min_inliers:
            self.last_inliers = 0
            return None, None
        p1, status, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **_LK_PARAMS)
        ok = status.reshape(-1) == 1
        a, b = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
        if len(a) < cfg.min_inliers:
            self.last_inliers = len(a)
            return None, None
        affine, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                                      ransacReprojThreshold=cfg.ransac_threshold,
                                                      maxIters=2000, confidence=0.995)
        self.last_inliers = int(inliers.sum()) if inliers is not None else 0
        if affine is None or self.last_inliers < cfg.min_inliers:
            return None, None
        step = np.vstack([affine, [0.0, 0.0, 1.0]])
        s = self.scale
        to_small = np.diag([s, s, 1.0])
        return np.linalg.inv(to_small) @ step @ to_small, b[inliers.reshape(-1) == 1]
