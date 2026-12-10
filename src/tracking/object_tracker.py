"""Multi-object tracking with ByteTrack and per-object trajectory history.

ByteTrack (Ultralytics implementation) performs the frame-to-frame association. This module
adds what ByteTrack does not keep: a bounded, timestamped trajectory for every track, in both
current-image and stabilised reference-frame coordinates, plus bookkeeping used by counting
and speed estimation (first/last seen, counted flag, estimated speed).
"""

from __future__ import annotations

from argparse import Namespace
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from config.settings import TrackingConfig
from src.detection.detector import DetectionBatch
from src.utils.geometry import PointTransform, transform_box
from src.utils.logger import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class Observation:
    """One measurement of a tracked object."""

    timestamp: float
    frame_index: int
    bbox: np.ndarray          # x1, y1, x2, y2 in the current image
    ref_bbox: np.ndarray      # bounding box in reference-frame coordinates
    confidence: float

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2])

    @property
    def ref_center(self) -> np.ndarray:
        return np.array([(self.ref_bbox[0] + self.ref_bbox[2]) / 2, (self.ref_bbox[1] + self.ref_bbox[3]) / 2])

    @property
    def ref_bottom_center(self) -> np.ndarray:
        return np.array([(self.ref_bbox[0] + self.ref_bbox[2]) / 2, self.ref_bbox[3]])


@dataclass
class TrackedObject:
    """State and history of one tracked object."""

    track_id: int
    class_id: int
    class_name: str
    first_seen: float
    first_frame: int
    history: deque[Observation]
    last_seen: float = 0.0
    last_frame: int = -1
    confidence: float = 0.0
    is_visible: bool = True
    counted: bool = False
    count_timestamp: float | None = None
    speed: float | None = None                    # smoothed speed magnitude (calibration units / s)
    along_belt_speed: float | None = None         # signed component along the belt direction
    velocity: tuple[float, float] | None = None   # (vx, vy) in calibration units / s
    speed_valid: bool = False
    extra: dict = field(default_factory=dict)

    # ---- convenience accessors -------------------------------------------------
    @property
    def last(self) -> Observation:
        return self.history[-1]

    @property
    def bbox(self) -> np.ndarray:
        """Current bounding box in image coordinates."""
        return self.last.bbox

    @property
    def ref_bbox(self) -> np.ndarray:
        return self.last.ref_bbox

    @property
    def current_center(self) -> np.ndarray:
        return self.last.center

    @property
    def previous_center(self) -> np.ndarray | None:
        return self.history[-2].center if len(self.history) > 1 else None

    @property
    def ref_center(self) -> np.ndarray:
        return self.last.ref_center

    @property
    def previous_ref_center(self) -> np.ndarray | None:
        return self.history[-2].ref_center if len(self.history) > 1 else None

    @property
    def age_s(self) -> float:
        return self.last_seen - self.first_seen

    def trajectory(self, reference: bool = False, n: int | None = None) -> np.ndarray:
        """Centre trajectory as ``(N, 2)`` (image or reference coordinates)."""
        obs = list(self.history)[-n:] if n else list(self.history)
        if not obs:
            return np.zeros((0, 2))
        return np.array([o.ref_center if reference else o.center for o in obs])


def build_bytetrack_args(cfg: TrackingConfig, fps: float) -> Namespace:
    """Translate the YAML tracking section into BYTETracker arguments."""
    return Namespace(
        tracker_type="bytetrack",
        track_high_thresh=cfg.track_high_thresh,
        track_low_thresh=cfg.track_low_thresh,
        new_track_thresh=cfg.new_track_thresh,
        track_buffer=max(1, int(round(cfg.track_buffer_s * fps))),
        match_thresh=cfg.match_thresh,
        fuse_score=cfg.fuse_score,
    )


class ObjectTracker:
    """ByteTrack wrapper maintaining :class:`TrackedObject` histories.

    Args:
        config: Tracking settings.
        fps: Nominal frame rate, used to convert ``track_buffer_s`` into frames for ByteTrack.
    """

    def __init__(self, config: TrackingConfig, fps: float = 30.0) -> None:
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.config = config
        self.fps = fps
        self._tracker = BYTETracker(build_bytetrack_args(config, fps))
        self._tracks: dict[int, TrackedObject] = {}
        self.total_tracks_created = 0

    def reset(self) -> None:
        """Forget all tracks and restart IDs."""
        self._tracker.reset()
        self._tracks.clear()
        self.total_tracks_created = 0

    @property
    def tracks(self) -> dict[int, TrackedObject]:
        """All tracks still kept in memory (visible or temporarily lost)."""
        return self._tracks

    @property
    def visible_tracks(self) -> list[TrackedObject]:
        """Tracks matched to a detection in the most recent frame."""
        return [t for t in self._tracks.values() if t.is_visible]

    def update(self, detections: DetectionBatch, timestamp: float, frame_index: int,
               to_reference: PointTransform | None = None) -> list[TrackedObject]:
        """Associate detections of a new frame with existing tracks.

        Args:
            detections: Detections of the current frame.
            timestamp: Frame timestamp in seconds (real elapsed time, not frame count).
            frame_index: Index of the frame.
            to_reference: Optional mapping from current-image to reference-frame coordinates
                (camera-motion compensation). Identity when ``None``.

        Returns:
            Tracks visible in this frame.
        """
        output = self._tracker.update(detections)
        for track in self._tracks.values():
            track.is_visible = False

        for row in np.asarray(output).reshape(-1, 8):
            x1, y1, x2, y2, tid, score, cls, idx = row
            tid, idx = int(tid), int(idx)
            # Use the raw detection box (the measurement) rather than the Kalman state.
            bbox = detections.xyxy[idx].astype(np.float64) if 0 <= idx < len(detections) \
                else np.array([x1, y1, x2, y2], dtype=np.float64)
            obs = Observation(timestamp=timestamp, frame_index=frame_index, bbox=bbox,
                              ref_bbox=transform_box(bbox, to_reference), confidence=float(score))
            track = self._tracks.get(tid)
            if track is None:
                track = TrackedObject(track_id=tid, class_id=int(cls), class_name=detections.class_name(int(cls)),
                                      first_seen=timestamp, first_frame=frame_index,
                                      history=deque(maxlen=self.config.history_size))
                self._tracks[tid] = track
                self.total_tracks_created += 1
            track.history.append(obs)
            track.last_seen = timestamp
            track.last_frame = frame_index
            track.confidence = float(score)
            track.is_visible = True

        self._prune(timestamp)
        return self.visible_tracks

    def _prune(self, timestamp: float) -> None:
        stale = [tid for tid, t in self._tracks.items()
                 if timestamp - t.last_seen > self.config.stale_timeout_s]
        for tid in stale:
            del self._tracks[tid]
