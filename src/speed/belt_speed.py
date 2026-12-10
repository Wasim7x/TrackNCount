"""Conveyor belt speed estimation, independent of object tracking.

The belt is measured from the motion of its own surface texture, never from tracked objects
(objects can slide, roll or be pushed independently of the belt):

1. Build a mask of the belt surface for the current frame: the belt ROI (reference
   coordinates, mapped through the camera motion), eroded to drop the static belt edges, minus
   every detected object (dilated) so parcels cannot contaminate the measurement.
2. Measure surface motion between the previous and current frame:

   * ``lk`` (default): Shi-Tomasi corners + pyramidal Lucas-Kanade with forward-backward
     validation. The belt in the demo footage is largely textureless, so sparse tracking of
     its scuff marks is much more reliable than dense flow.
   * ``farneback``: dense Farneback flow sampled only where the image has texture.

3. Stabilise both ends of every displacement with the camera-motion transform, map them through
   the calibration and project onto the belt direction.
4. Robust aggregation (median + MAD outlier rejection), then speed = displacement / real dt.
5. Rolling-median + EMA smoothing, trend (accelerating / decelerating) and a stop detector with
   hysteresis and minimum duration.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

from config.settings import BeltSpeedConfig
from src.speed.calibration import Calibration
from src.utils.geometry import PolygonROI, apply_homogeneous, boxes_mask
from src.utils.logger import get_logger

log = get_logger(__name__)


class BeltStatus(str, Enum):
    RUNNING = "RUNNING"
    STOPPED = "STOPPED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class BeltSpeedReading:
    """Belt speed state after one frame."""

    timestamp: float
    speed: float | None             # smoothed, signed (+ = configured direction), calibration units / s
    raw_speed: float | None         # this frame's unsmoothed measurement
    unit: str
    status: BeltStatus
    trend: str                      # accelerating | decelerating | steady | unknown
    n_features: int
    valid: bool                     # True if this frame produced a measurement
    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # x0,y0,x1,y1 (current image)


class TimeWindowSmoother:
    """Rolling median over a time window followed by an exponential moving average."""

    def __init__(self, window_s: float, ema_alpha: float) -> None:
        self.window_s = window_s
        self.alpha = ema_alpha
        self._buf: deque[tuple[float, float]] = deque()
        self.value: float | None = None

    def update(self, timestamp: float, value: float) -> float:
        self._buf.append((timestamp, value))
        while self._buf and timestamp - self._buf[0][0] > self.window_s:
            self._buf.popleft()
        median = float(np.median([v for _, v in self._buf]))
        self.value = median if self.value is None else self.alpha * median + (1 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._buf.clear()
        self.value = None


class StopDetector:
    """Hysteresis state machine: STOPPED after staying below ``threshold`` for ``min_duration``."""

    def __init__(self, threshold: float, min_duration_s: float, resume_factor: float = 2.0) -> None:
        self.threshold = threshold
        self.min_duration_s = min_duration_s
        self.resume_threshold = threshold * resume_factor
        self.status = BeltStatus.UNKNOWN
        self._below_since: float | None = None
        self._above_since: float | None = None
        self.stop_events: list[float] = []

    def update(self, timestamp: float, speed: float) -> BeltStatus:
        s = abs(speed)
        if self.status is BeltStatus.STOPPED:
            if s > self.resume_threshold:
                self._above_since = self._above_since if self._above_since is not None else timestamp
                if timestamp - self._above_since >= self.min_duration_s / 2:
                    self.status = BeltStatus.RUNNING
                    self._below_since = None
            else:
                self._above_since = None
            return self.status
        if s < self.threshold:
            self._below_since = self._below_since if self._below_since is not None else timestamp
            if timestamp - self._below_since >= self.min_duration_s:
                self.status = BeltStatus.STOPPED
                self._above_since = None
                self.stop_events.append(self._below_since)
            # otherwise keep the current status until the stop is confirmed
        else:
            self._below_since = None
            self.status = BeltStatus.RUNNING
        return self.status

    def mark_unknown(self) -> None:
        self.status = BeltStatus.UNKNOWN
        self._below_since = self._above_since = None


class BeltSpeedEstimator:
    """Estimates belt surface speed from optical flow inside the belt ROI.

    Args:
        config: Belt-speed settings.
        calibration: Pixel -> world mapping of the belt plane.
        roi: Belt surface polygon in reference-frame pixels.
        direction: Direction of belt travel in the reference image ``(dx, dy)``.
        scale: Scale of the grayscale images given to :meth:`update` relative to full resolution.
    """

    def __init__(self, config: BeltSpeedConfig, calibration: Calibration, roi: PolygonROI,
                 direction: np.ndarray | list, scale: float = 0.5) -> None:
        self.config = config
        self.calibration = calibration
        self.roi = roi
        self.scale = scale
        self.direction_image = np.asarray(direction, dtype=np.float64) / np.linalg.norm(direction)
        self.direction_world = calibration.direction_in_world(roi.centroid, self.direction_image)
        # World length of a 0.5 px displacement at the ROI centre (noise floor for outlier rejection).
        c = roi.centroid
        self._noise_floor = float(np.linalg.norm(np.diff(
            calibration.to_world(np.vstack([c, c + 0.5 * self.direction_image])), axis=0)))
        self.stop_threshold = config.stop_threshold_m if calibration.is_metric else config.stop_threshold_px
        self.smoother = TimeWindowSmoother(config.smoothing_window_s, config.ema_alpha)
        self.stop_detector = StopDetector(self.stop_threshold, config.stop_min_duration_s, config.resume_factor)
        self.history: deque[tuple[float, float | None, str]] = deque()
        self._trend_buf: deque[tuple[float, float]] = deque()
        self._prev_gray: np.ndarray | None = None
        self._prev_cur_to_ref = np.eye(3)
        self._prev_t: float | None = None
        self._last_valid_t: float | None = None
        self.last_reading: BeltSpeedReading | None = None

    @property
    def unit(self) -> str:
        return self.calibration.speed_unit

    def reset(self) -> None:
        self.smoother.reset()
        self.stop_detector = StopDetector(self.stop_threshold, self.config.stop_min_duration_s,
                                          self.config.resume_factor)
        self.history.clear()
        self._trend_buf.clear()
        self._prev_gray = None
        self._prev_t = None
        self._last_valid_t = None

    # ------------------------------------------------------------------ masks & flow
    def belt_mask(self, shape: tuple[int, int], ref_to_cur: np.ndarray | None,
                  boxes: np.ndarray | None) -> np.ndarray:
        """Belt-surface mask at the working scale, excluding detected objects."""
        transform = None if ref_to_cur is None else (lambda p: apply_homogeneous(ref_to_cur, p))
        mask = self.roi.mask(shape, transform, scale=self.scale, erode=int(self.config.roi_erode * self.scale))
        if boxes is not None and len(boxes):
            mask[boxes_mask(shape, boxes, self.scale, self.config.box_margin) > 0] = 0
        return mask

    def _flow_lk(self, prev: np.ndarray, cur: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        p0 = cv2.goodFeaturesToTrack(prev, cfg.max_features, cfg.quality_level, cfg.min_distance, mask=mask,
                                     blockSize=5)
        if p0 is None or len(p0) == 0:
            return np.zeros((0, 2)), np.zeros((0, 2))
        params = dict(winSize=(cfg.lk_window, cfg.lk_window), maxLevel=cfg.lk_levels,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **params)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **params)
        fb = np.linalg.norm(p0.reshape(-1, 2) - p0r.reshape(-1, 2), axis=1)
        ok = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < cfg.fb_threshold)
        return p0.reshape(-1, 2)[ok].astype(np.float64), p1.reshape(-1, 2)[ok].astype(np.float64)

    def _flow_farneback(self, prev: np.ndarray, cur: np.ndarray,
                        mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        gx = cv2.Sobel(prev, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(prev, cv2.CV_32F, 0, 1, ksize=3)
        texture = np.hypot(gx, gy)
        step = max(1, cfg.farneback_grid_step)
        gy_idx, gx_idx = np.mgrid[0:prev.shape[0]:step, 0:prev.shape[1]:step]
        sel = (mask[gy_idx, gx_idx] > 0) & (texture[gy_idx, gx_idx] >= cfg.texture_threshold)
        yy, xx = gy_idx[sel], gx_idx[sel]
        p0 = np.stack([xx, yy], axis=1).astype(np.float64)
        return p0, p0 + flow[yy, xx].astype(np.float64)

    # ------------------------------------------------------------------ main update
    def update(self, gray: np.ndarray, timestamp: float, ref_to_cur: np.ndarray | None = None,
               boxes: np.ndarray | None = None) -> BeltSpeedReading:
        """Process the next grayscale frame (at ``scale``).

        Args:
            gray: Grayscale frame at the working scale.
            timestamp: Frame time in seconds.
            ref_to_cur: Camera motion (reference -> current, full resolution); identity if None.
            boxes: Detected object boxes ``(N, 4)`` in full-resolution current-frame pixels.
        """
        ref_to_cur = np.eye(3) if ref_to_cur is None else ref_to_cur
        cur_to_ref = np.linalg.inv(ref_to_cur)
        raw, n_feat, vectors = None, 0, np.zeros((0, 4))

        if self._prev_gray is not None and self._prev_t is not None and timestamp > self._prev_t \
                and self._prev_gray.shape == gray.shape:
            mask = self.belt_mask(gray.shape, ref_to_cur, boxes)
            # Work on the bounding rectangle of the belt only (cheaper features and flow).
            x0, y0, x1, y1 = self.roi.bounding_rect(lambda p: apply_homogeneous(ref_to_cur, p), self.scale,
                                                    pad=16, shape=gray.shape)
            crop = (slice(y0, y1), slice(x0, x1))
            flow = self._flow_farneback if self.config.method == "farneback" else self._flow_lk
            p0, p1 = flow(self._prev_gray[crop], gray[crop], mask[crop])
            offset = np.array([x0, y0], dtype=np.float64)
            raw, n_feat, vectors = self._measure(p0 + offset, p1 + offset, cur_to_ref, timestamp - self._prev_t)

        self._prev_gray = gray
        self._prev_cur_to_ref = cur_to_ref
        self._prev_t = timestamp
        return self._finalise(timestamp, raw, n_feat, vectors)

    def _measure(self, p0: np.ndarray, p1: np.ndarray, cur_to_ref: np.ndarray,
                 dt: float) -> tuple[float | None, int, np.ndarray]:
        if len(p0) < self.config.min_features:
            return None, len(p0), np.zeros((0, 4))
        full0, full1 = p0 / self.scale, p1 / self.scale
        ref0 = apply_homogeneous(self._prev_cur_to_ref, full0)
        ref1 = apply_homogeneous(cur_to_ref, full1)
        along = (self.calibration.to_world(ref1) - self.calibration.to_world(ref0)) @ self.direction_world
        med = float(np.median(along))
        mad = 1.4826 * float(np.median(np.abs(along - med)))
        tol = max(3.0 * mad, 0.15 * abs(med), self._noise_floor)
        inliers = np.abs(along - med) <= tol
        if inliers.sum() < self.config.min_features:
            return None, int(inliers.sum()), np.zeros((0, 4))
        displacement = float(np.mean(along[inliers]))
        vectors = np.hstack([full0[inliers], full1[inliers]])
        return displacement / dt, int(inliers.sum()), vectors

    def _finalise(self, timestamp: float, raw: float | None, n_feat: int, vectors: np.ndarray) -> BeltSpeedReading:
        valid = raw is not None
        if valid:
            speed = self.smoother.update(timestamp, raw)
            status = self.stop_detector.update(timestamp, speed)
            self._last_valid_t = timestamp
        else:
            speed = self.smoother.value
            stale = self._last_valid_t is None or timestamp - self._last_valid_t > 1.0
            if stale:
                self.stop_detector.mark_unknown()
                speed = None
            status = self.stop_detector.status
        trend = self._trend(timestamp, speed)
        self.history.append((timestamp, speed, status.value))
        while self.history and timestamp - self.history[0][0] > self.config.history_s:
            self.history.popleft()
        reading = BeltSpeedReading(timestamp, speed, raw, self.unit, status, trend, n_feat, valid, vectors)
        self.last_reading = reading
        return reading

    def _trend(self, timestamp: float, speed: float | None) -> str:
        if speed is None:
            self._trend_buf.clear()
            return "unknown"
        self._trend_buf.append((timestamp, speed))
        while len(self._trend_buf) > 2 and timestamp - self._trend_buf[1][0] >= self.config.trend_window_s:
            self._trend_buf.popleft()
        t0, v0 = self._trend_buf[0]
        if timestamp - t0 < 0.5 * self.config.trend_window_s:
            return "unknown"
        ref = max(abs(v0), self.stop_threshold)
        change = (abs(speed) - abs(v0)) / ref
        if change > self.config.trend_threshold:
            return "accelerating"
        if change < -self.config.trend_threshold:
            return "decelerating"
        return "steady"
