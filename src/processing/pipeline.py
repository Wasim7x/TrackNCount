"""Per-frame monitoring pipeline: preprocessing -> detection -> stabilisation -> tracking ->
counting -> object speed -> belt speed -> results.

``ConveyorMonitor`` contains no video I/O, so it can be driven by the CLI, the dashboard or
tests with arbitrary frames and timestamps.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np

from config.settings import Settings
from src.counting.object_counter import LineCounter
from src.detection.detector import DetectionBatch, ObjectDetector
from src.processing.camera_motion import CameraMotionEstimator
from src.processing.results import FrameResult, TrackSnapshot
from src.speed.belt_speed import BeltSpeedEstimator
from src.speed.calibration import Calibration
from src.speed.object_speed import ObjectSpeedEstimator
from src.tracking.object_tracker import ObjectTracker
from src.utils.geometry import PolygonROI
from src.utils.logger import get_logger
from src.utils.video_utils import validate_frame
from src.visualization.annotator import Annotator

log = get_logger(__name__)


class FramePreprocessor:
    """Prepares the inputs each stage needs from a raw BGR frame."""

    def __init__(self, clahe: bool = False, clip_limit: float = 2.0, motion_scale: float = 0.5) -> None:
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)) if clahe else None
        self.motion_scale = motion_scale

    def detection_input(self, frame: np.ndarray) -> np.ndarray:
        """Optionally contrast-normalised colour frame for the detector."""
        if self.clahe is None:
            return frame
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def motion_input(self, frame: np.ndarray) -> np.ndarray:
        """Downscaled grayscale image for optical flow and camera-motion estimation."""
        small = cv2.resize(frame, None, fx=self.motion_scale, fy=self.motion_scale, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


class ConveyorMonitor:
    """Owns all processing stages and runs them on one frame at a time.

    Args:
        settings: Full configuration.
        frame_size: ``(width, height)`` of the input frames.
        fps: Nominal source frame rate (ByteTrack buffer sizing only; speeds use timestamps).
        detector: Optional pre-built detector (dependency injection / model reuse).
        calibration: Optional calibration overriding ``settings.calibration``.
    """

    def __init__(self, settings: Settings, frame_size: tuple[int, int], fps: float,
                 detector: Any | None = None, calibration: Calibration | None = None) -> None:
        self.settings = settings
        self.frame_size = frame_size
        scale = settings.preprocessing.motion_scale
        self.preprocessor = FramePreprocessor(settings.preprocessing.clahe, settings.preprocessing.clahe_clip_limit,
                                              scale)
        self.calibration = calibration or Calibration.from_config(settings.calibration)
        self.roi = PolygonROI(settings.belt.roi)
        self.detector = detector if detector is not None else ObjectDetector(settings.detection)
        self.tracker = ObjectTracker(settings.tracking, fps)
        cnt = settings.counting
        self.counter = LineCounter(cnt.line, cnt.direction, cnt.hysteresis_px, cnt.anchor,
                                   rate_window_s=cnt.rate_window_s)
        self.camera = CameraMotionEstimator(settings.camera_motion, self.roi, scale)
        self.belt_speed = BeltSpeedEstimator(settings.belt_speed, self.calibration, self.roi,
                                             settings.belt.direction, scale)
        self.object_speed = ObjectSpeedEstimator(settings.object_speed, self.calibration,
                                                 self.belt_speed.direction_world, frame_size)
        self.annotator = Annotator(settings.visualization, self.calibration, self.roi, self.counter)
        self._start_ts: float | None = None
        self._known_ids: set[int] = set()
        # Camera motion + belt speed are CPU (OpenCV) work that can overlap with GPU inference.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="motion") \
            if settings.processing.parallel_stages else None
        self._prev_raw_boxes = np.zeros((0, 4))
        self._prev_belt_boxes = np.zeros((0, 4))
        self._motion_timings: dict[str, float] = {}
        log.info("Pipeline ready | calibration: %s | belt method: %s | camera compensation: %s",
                 self.calibration.status_label, settings.belt_speed.method, settings.camera_motion.enabled)

    def reset(self) -> None:
        """Restart counting/tracking (e.g. when a looping video restarts)."""
        self.tracker.reset()
        self.counter.reset()
        self.camera.reset()
        self.belt_speed.reset()
        self.object_speed.forget(list(self._known_ids))
        self._known_ids.clear()
        self._start_ts = None

    def close(self) -> None:
        """Release the worker thread."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def on_stream_restart(self) -> None:
        """A looping file jumped back to its start: drop motion state but keep the counts."""
        self.camera.reset()
        self.belt_speed.reset()
        self.object_speed.forget(list(self._known_ids))

    # ------------------------------------------------------------------ helpers
    def _filter_on_belt(self, detections: DetectionBatch) -> DetectionBatch:
        cfg = self.settings.detection
        if not cfg.roi_filter or len(detections) == 0:
            return detections
        anchors_ref = self.camera.to_reference(detections.bottom_centers)
        keep = self.roi.contains(anchors_ref, margin=cfg.roi_margin)
        return detections[keep]

    def _release_lost_tracks(self) -> None:
        current = set(self.tracker.tracks)
        gone = self._known_ids - current
        if gone:
            self.counter.forget(gone)
            self.object_speed.forget(gone)
        self._known_ids = current

    def _detect(self, image: np.ndarray, timings: dict[str, float]) -> DetectionBatch:
        t0 = time.perf_counter()
        raw = self.detector.detect(image)
        timings["detect"] = (time.perf_counter() - t0) * 1000
        return raw

    def _motion_stages(self, gray: np.ndarray, timestamp: float, belt_boxes: np.ndarray,
                       raw_boxes: np.ndarray) -> tuple[np.ndarray, Any]:
        """Camera-motion compensation followed by belt-speed estimation.

        Belt speed masks *all* detections (including off-belt clutter overlapping the belt edge);
        camera motion only masks on-belt objects, so static background parcels stay usable.
        """
        t0 = time.perf_counter()
        ref_to_cur = self.camera.update(gray, belt_boxes)
        t1 = time.perf_counter()
        belt = self.belt_speed.update(gray, timestamp, ref_to_cur, raw_boxes)
        self._motion_timings = {"camera": (t1 - t0) * 1000, "belt_speed": (time.perf_counter() - t1) * 1000}
        return ref_to_cur, belt

    # ------------------------------------------------------------------ main entry
    def process(self, frame: np.ndarray, timestamp: float, frame_index: int, annotate: bool = True,
                fps: float = 0.0) -> FrameResult:
        """Run every stage on one frame and return the aggregated result.

        Args:
            frame: BGR image.
            timestamp: Frame time in seconds (decoder or wall-clock time).
            frame_index: Frame number.
            annotate: Produce an annotated copy of the frame.
            fps: Current processing-rate estimate shown in the overlay.
        """
        validate_frame(frame)
        if self._start_ts is None:
            self._start_ts = timestamp
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        det_input = self.preprocessor.detection_input(frame)
        gray = self.preprocessor.motion_input(frame)
        timings["preprocess"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        if self._executor is not None:
            # Concurrent mode: the motion stages mask objects with the previous frame's boxes
            # (box margins in the config cover one frame of motion) while YOLO runs.
            future = self._executor.submit(self._motion_stages, gray, timestamp,
                                           self._prev_belt_boxes, self._prev_raw_boxes)
            raw = self._detect(det_input, timings)
            _, belt = future.result()
        else:
            raw = self._detect(det_input, timings)
            prelim = self._filter_on_belt(raw)          # previous frame's camera transform
            _, belt = self._motion_stages(gray, timestamp, prelim.xyxy, raw.xyxy)
        timings["detect_and_motion"] = (time.perf_counter() - t0) * 1000
        timings.update(self._motion_timings)
        on_belt = self._filter_on_belt(raw)
        self._prev_raw_boxes, self._prev_belt_boxes = raw.xyxy, on_belt.xyxy

        t0 = time.perf_counter()
        visible = self.tracker.update(on_belt, timestamp, frame_index, self.camera.to_reference)
        self._release_lost_tracks()
        timings["track"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        events = self.counter.update(visible, timestamp, frame_index)
        timings["count"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        self.object_speed.update(visible, timestamp)
        timings["object_speed"] = (time.perf_counter() - t0) * 1000

        result = FrameResult(
            frame_index=frame_index, timestamp=timestamp,
            total_count=self.counter.total_count, class_counts=dict(self.counter.class_counts),
            visible_count=len(visible), on_line=self.counter.objects_on_line(visible), new_events=events,
            count_rate_per_min=self.counter.rate_per_minute(timestamp, timestamp - self._start_ts),
            tracks=[TrackSnapshot.from_track(t) for t in sorted(visible, key=lambda t: t.track_id)],
            detections=len(on_belt), raw_detections=len(raw), belt=belt,
            speed_unit=self.calibration.speed_unit, calibration_label=self.calibration.status_label,
            calibration_metric=self.calibration.is_metric, camera_offset=self.camera.offset,
            camera_reliable=self.camera.reliable, timings_ms=timings, fps=fps)

        if annotate:
            t0 = time.perf_counter()
            result.annotated = self.annotator.draw(frame, result, visible, self.camera.to_current)
            timings["annotate"] = (time.perf_counter() - t0) * 1000
        return result
