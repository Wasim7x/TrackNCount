"""Individual object speed estimation.

For every track, the bottom-centre of its stabilised bounding box (the point where the object
touches the belt plane, so the belt-plane calibration applies) is mapped to world
coordinates. Velocity is the least-squares slope of position versus **actual timestamps**
over a sliding window, which is far less noisy than differencing two frames, and copes with
irregular frame intervals and dropped frames. Successive estimates are smoothed with an
exponential moving average.

Samples are skipped while the box touches the image border: a partially visible object grows
or shrinks as it enters or leaves, and its box anchor then moves at a different speed from the
object itself.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from config.settings import ObjectSpeedConfig
from src.speed.calibration import Calibration
from src.tracking.object_tracker import TrackedObject


@dataclass(frozen=True)
class SpeedEstimate:
    """Velocity estimate for one object."""

    speed: float                    # magnitude, calibration units per second
    velocity: tuple[float, float]   # (vx, vy) in calibration units per second
    along_belt: float | None        # signed component along the belt direction
    samples: int
    valid: bool


def fit_velocity(times: np.ndarray, positions: np.ndarray) -> tuple[float, float]:
    """Least-squares velocity ``(vx, vy)`` of ``positions (N, 2)`` sampled at ``times (N,)``.

    Raises:
        ValueError: with fewer than two samples or zero time span.
    """
    t = np.asarray(times, dtype=np.float64)
    p = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
    if len(t) < 2 or len(t) != len(p):
        raise ValueError("At least two (time, position) samples are required")
    tc = t - t.mean()
    denom = float(tc @ tc)
    if denom <= 1e-12:
        raise ValueError("Samples must span a non-zero time interval")
    v = tc @ (p - p.mean(axis=0)) / denom
    return float(v[0]), float(v[1])


def instantaneous_speed(p0: np.ndarray, p1: np.ndarray, t0: float, t1: float) -> float:
    """Speed = distance / time between two observations (helper for tests and docs)."""
    dt = t1 - t0
    if dt <= 0:
        raise ValueError("Timestamps must be strictly increasing")
    return float(np.linalg.norm(np.asarray(p1, float) - np.asarray(p0, float)) / dt)


class ObjectSpeedEstimator:
    """Maintains per-track world-coordinate samples and smoothed speeds.

    Args:
        config: Object-speed settings.
        calibration: Pixel -> world mapping (applied to stabilised reference coordinates).
        belt_direction_world: Unit vector of belt travel in world coordinates, used for the
            signed along-belt component (``None`` disables it).
        frame_size: ``(width, height)`` of the video, for the border test.
    """

    def __init__(self, config: ObjectSpeedConfig, calibration: Calibration,
                 belt_direction_world: np.ndarray | None = None,
                 frame_size: tuple[int, int] | None = None) -> None:
        self.config = config
        self.calibration = calibration
        self.belt_direction = None if belt_direction_world is None else np.asarray(belt_direction_world, float)
        self.frame_size = frame_size
        self._samples: dict[int, deque[tuple[float, float, float]]] = {}
        self._smoothed: dict[int, tuple[float, float]] = {}

    @property
    def unit(self) -> str:
        return self.calibration.speed_unit

    def _anchor(self, track: TrackedObject) -> np.ndarray:
        b = track.ref_bbox
        if self.config.anchor == "bottom_center":
            return np.array([(b[0] + b[2]) / 2.0, b[3]])
        return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])

    def _touches_border(self, bbox: np.ndarray) -> bool:
        if self.frame_size is None:
            return False
        w, h = self.frame_size
        m = self.config.edge_margin
        x1, y1, x2, y2 = bbox[:4]
        return x1 <= m or y1 <= m or x2 >= w - 1 - m or y2 >= h - 1 - m

    def add_sample(self, track_id: int, timestamp: float, world_point: np.ndarray) -> None:
        """Append a world-coordinate observation for ``track_id``."""
        buf = self._samples.setdefault(track_id, deque(maxlen=512))
        if buf and timestamp - buf[-1][0] > self.config.max_gap_s:
            buf.clear()
            self._smoothed.pop(track_id, None)
        if buf and timestamp <= buf[-1][0]:
            return
        buf.append((timestamp, float(world_point[0]), float(world_point[1])))
        while buf and timestamp - buf[0][0] > self.config.window_s:
            buf.popleft()

    def estimate(self, track_id: int) -> SpeedEstimate | None:
        """Current smoothed estimate for ``track_id`` (``None`` if not enough samples yet)."""
        buf = self._samples.get(track_id)
        if not buf or len(buf) < max(2, self.config.min_samples):
            return None
        arr = np.asarray(buf)
        vx, vy = fit_velocity(arr[:, 0], arr[:, 1:3])
        prev = self._smoothed.get(track_id)
        if prev is not None:
            a = self.config.ema_alpha
            vx, vy = a * vx + (1 - a) * prev[0], a * vy + (1 - a) * prev[1]
        self._smoothed[track_id] = (vx, vy)
        along = None
        if self.belt_direction is not None:
            along = float(vx * self.belt_direction[0] + vy * self.belt_direction[1])
        return SpeedEstimate(float(np.hypot(vx, vy)), (vx, vy), along, len(buf), True)

    def update(self, tracks: Iterable[TrackedObject], timestamp: float) -> dict[int, SpeedEstimate]:
        """Add the current observation of each visible track and refresh its speed fields."""
        results: dict[int, SpeedEstimate] = {}
        for track in tracks:
            if not self._touches_border(track.bbox):
                world = self.calibration.to_world(self._anchor(track))[0]
                self.add_sample(track.track_id, timestamp, world)
            est = self.estimate(track.track_id)
            if est is None:
                track.speed_valid = False
                continue
            track.speed, track.velocity, track.along_belt_speed = est.speed, est.velocity, est.along_belt
            track.speed_valid = True
            results[track.track_id] = est
        return results

    def forget(self, track_ids: Iterable[int]) -> None:
        """Release state of tracks that no longer exist."""
        for tid in track_ids:
            self._samples.pop(tid, None)
            self._smoothed.pop(tid, None)
