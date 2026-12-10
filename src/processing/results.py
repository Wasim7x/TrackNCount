"""Result containers produced by the pipeline (results-aggregation stage)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from src.counting.object_counter import CrossingEvent
from src.speed.belt_speed import BeltSpeedReading
from src.tracking.object_tracker import TrackedObject


@dataclass(frozen=True)
class TrackSnapshot:
    """Immutable, UI-friendly view of a tracked object in one frame."""

    track_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]
    speed: float | None
    along_belt_speed: float | None
    speed_valid: bool
    counted: bool
    age_s: float

    @classmethod
    def from_track(cls, t: TrackedObject) -> "TrackSnapshot":
        return cls(t.track_id, t.class_name, t.confidence, tuple(float(v) for v in t.bbox),
                   t.speed if t.speed_valid else None, t.along_belt_speed if t.speed_valid else None,
                   t.speed_valid, t.counted, t.age_s)


@dataclass
class FrameResult:
    """Everything measured on one frame."""

    frame_index: int
    timestamp: float
    total_count: int
    class_counts: dict[str, int]
    visible_count: int
    on_line: list[int]
    new_events: list[CrossingEvent]
    count_rate_per_min: float | None
    tracks: list[TrackSnapshot]
    detections: int
    raw_detections: int
    belt: BeltSpeedReading
    speed_unit: str
    calibration_label: str
    calibration_metric: bool
    camera_offset: tuple[float, float]
    camera_reliable: bool
    timings_ms: dict[str, float]
    fps: float = 0.0
    annotated: np.ndarray | None = None

    def metrics_row(self) -> dict[str, Any]:
        """Flat per-frame record for the metrics CSV."""
        speeds = [t.speed for t in self.tracks if t.speed is not None]
        return {
            "frame": self.frame_index,
            "timestamp_s": round(self.timestamp, 4),
            "total_count": self.total_count,
            "visible_objects": self.visible_count,
            "detections_on_belt": self.detections,
            "detections_raw": self.raw_detections,
            "new_counts": sum(1 for e in self.new_events if e.counted),
            "belt_speed": None if self.belt.speed is None else round(self.belt.speed, 4),
            "belt_speed_raw": None if self.belt.raw_speed is None else round(self.belt.raw_speed, 4),
            "belt_status": self.belt.status.value,
            "belt_trend": self.belt.trend,
            "belt_features": self.belt.n_features,
            "mean_object_speed": round(float(np.mean(speeds)), 4) if speeds else None,
            "speed_unit": self.speed_unit,
            "camera_dx": round(self.camera_offset[0], 2),
            "camera_dy": round(self.camera_offset[1], 2),
            "camera_reliable": self.camera_reliable,
            "processing_fps": round(self.fps, 2),
            **{f"t_{k}_ms": round(v, 2) for k, v in self.timings_ms.items()},
        }


@dataclass
class RunSummary:
    """Aggregate statistics of one processing run."""

    source: str
    frames_processed: int = 0
    video_duration_s: float = 0.0
    wall_time_s: float = 0.0
    mean_fps: float = 0.0
    total_count: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    reverse_crossings: int = 0
    tracks_created: int = 0
    speed_unit: str = "px/s"
    calibration: str = ""
    belt_speed_mean: float | None = None
    belt_speed_min: float | None = None
    belt_speed_max: float | None = None
    belt_stop_events: int = 0
    frames_belt_stopped: int = 0
    frame_errors: int = 0
    count_events: list[dict[str, Any]] = field(default_factory=list)
    output_video: str | None = None
    metrics_csv: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
