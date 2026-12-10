"""Typed, validated access to ``config/config.yaml``.

Every tunable parameter of the pipeline lives in the YAML file; this module turns it into
nested dataclasses so the rest of the code base never touches raw dictionaries and typos in the
configuration fail fast with a clear message.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config" / "config.yaml"

Point = tuple[float, float]


class ConfigError(ValueError):
    """Raised when the configuration file is missing or invalid."""


def resolve_path(path: str | Path | None) -> Path | None:
    """Resolve a path relative to the project root (absolute paths are returned unchanged)."""
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --------------------------------------------------------------------------- sections
@dataclass
class VideoConfig:
    source: str | int = "data/5903898-hd_1920_1080_30fps.mp4"
    fps_override: float | None = None
    use_container_timestamps: bool = True
    max_frames: int | None = None
    loop: bool = False


@dataclass
class PreprocessingConfig:
    clahe: bool = False
    clahe_clip_limit: float = 2.0
    motion_scale: float = 0.5


@dataclass
class DetectionConfig:
    model_path: str = "models/parcel_yoloworld_v2s.pt"
    base_model: str | None = "models/yolov8s-worldv2.pt"
    prompts: list[str] | None = None
    class_name: str | None = None
    classes: list[int] | None = None
    confidence: float = 0.10
    iou: float = 0.50
    imgsz: int = 960
    device: str = "auto"
    half: bool = True
    agnostic_nms: bool = True
    max_detections: int = 100
    min_box_area: float = 0.0
    roi_filter: bool = True
    roi_margin: float = 25.0
    warmup: bool = True


@dataclass
class TrackingConfig:
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.10
    new_track_thresh: float = 0.30
    track_buffer_s: float = 1.0
    match_thresh: float = 0.80
    fuse_score: bool = True
    stale_timeout_s: float = 1.5
    history_size: int = 120


@dataclass
class CountingConfig:
    line: list[list[float]] = field(default_factory=lambda: [[960, 250], [960, 760]])
    direction: str = "right_to_left"
    anchor: str = "center"
    hysteresis_px: float = 6.0
    rate_window_s: float = 60.0


@dataclass
class BeltConfig:
    roi: list[list[float]] = field(default_factory=list)
    direction: list[float] = field(default_factory=lambda: [-1.0, 0.0])


@dataclass
class CameraMotionConfig:
    enabled: bool = True
    max_features: int = 300
    quality_level: float = 0.01
    min_distance: int = 10
    min_inliers: int = 25
    ransac_threshold: float = 1.0
    roi_margin: int = 40
    box_margin: int = 20
    redetect_interval: int = 10


@dataclass
class CalibrationConfig:
    file: str | None = None
    mode: str = "pixel"
    pixels_per_metre: float | None = None
    image_points: list[list[float]] | None = None
    world_points: list[list[float]] | None = None
    verified: bool = False
    notes: str = ""


@dataclass
class ObjectSpeedConfig:
    anchor: str = "bottom_center"
    window_s: float = 0.6
    min_samples: int = 6
    ema_alpha: float = 0.35
    edge_margin: int = 12
    max_gap_s: float = 0.5


@dataclass
class BeltSpeedConfig:
    method: str = "lk"
    roi_erode: int = 14
    box_margin: int = 14
    max_features: int = 400
    quality_level: float = 0.005
    min_distance: int = 6
    min_features: int = 12
    fb_threshold: float = 0.8
    lk_window: int = 21
    lk_levels: int = 3
    farneback_grid_step: int = 6
    texture_threshold: float = 12.0
    smoothing_window_s: float = 0.5
    ema_alpha: float = 0.25
    stop_threshold_px: float = 12.0
    stop_threshold_m: float = 0.02
    stop_min_duration_s: float = 0.6
    resume_factor: float = 2.0
    trend_window_s: float = 1.0
    trend_threshold: float = 0.08
    history_s: float = 120.0


@dataclass
class VisualizationConfig:
    draw_belt_roi: bool = True
    draw_belt_features: bool = True
    draw_trails: bool = True
    trail_length: int = 25
    panel: bool = True
    font_scale: float = 0.8


@dataclass
class OutputConfig:
    save_video: bool = True
    video_dir: str = "outputs/annotated_videos"
    filename: str | None = None
    codecs: list[str] = field(default_factory=lambda: ["avc1", "mp4v"])
    save_metrics: bool = True
    metrics_dir: str = "outputs/metrics"
    log_dir: str = "outputs/logs"
    log_level: str = "INFO"


@dataclass
class ProcessingConfig:
    realtime: bool = False
    show_window: bool = False
    parallel_stages: bool = True
    continue_on_error: bool = True
    max_consecutive_errors: int = 10


_SECTIONS: dict[str, type] = {
    "video": VideoConfig,
    "preprocessing": PreprocessingConfig,
    "detection": DetectionConfig,
    "tracking": TrackingConfig,
    "counting": CountingConfig,
    "belt": BeltConfig,
    "camera_motion": CameraMotionConfig,
    "calibration": CalibrationConfig,
    "object_speed": ObjectSpeedConfig,
    "belt_speed": BeltSpeedConfig,
    "visualization": VisualizationConfig,
    "output": OutputConfig,
    "processing": ProcessingConfig,
}


@dataclass
class Settings:
    """Root configuration object."""

    video: VideoConfig = field(default_factory=VideoConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    counting: CountingConfig = field(default_factory=CountingConfig)
    belt: BeltConfig = field(default_factory=BeltConfig)
    camera_motion: CameraMotionConfig = field(default_factory=CameraMotionConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    object_speed: ObjectSpeedConfig = field(default_factory=ObjectSpeedConfig)
    belt_speed: BeltSpeedConfig = field(default_factory=BeltSpeedConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Settings":
        """Build settings from a (possibly partial) dictionary, rejecting unknown keys."""
        data = data or {}
        unknown = set(data) - set(_SECTIONS)
        if unknown:
            raise ConfigError(f"Unknown configuration section(s): {sorted(unknown)}")
        kwargs: dict[str, Any] = {}
        for name, section_cls in _SECTIONS.items():
            section_data = data.get(name) or {}
            if not isinstance(section_data, dict):
                raise ConfigError(f"Section '{name}' must be a mapping")
            valid = {f.name for f in dataclasses.fields(section_cls)}
            bad = set(section_data) - valid
            if bad:
                raise ConfigError(f"Unknown key(s) in section '{name}': {sorted(bad)}")
            kwargs[name] = section_cls(**section_data)
        settings = cls(**kwargs)
        settings.validate()
        return settings

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Settings":
        """Load and validate a YAML configuration file (default: ``config/config.yaml``)."""
        cfg_path = resolve_path(path) if path else DEFAULT_CONFIG_PATH
        if cfg_path is None or not cfg_path.is_file():
            raise ConfigError(f"Configuration file not found: {cfg_path}")
        try:
            with open(cfg_path, encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML in {cfg_path}: {exc}") from exc
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as plain dictionaries (e.g. for logging)."""
        return dataclasses.asdict(self)

    # ------------------------------------------------------------------ validation
    def validate(self) -> None:
        """Check value ranges and cross-field consistency."""
        d = self.detection
        _check(0.0 <= d.confidence <= 1.0, "detection.confidence must be in [0, 1]")
        _check(0.0 < d.iou <= 1.0, "detection.iou must be in (0, 1]")
        _check(d.imgsz >= 32 and d.imgsz % 32 == 0, "detection.imgsz must be a multiple of 32")

        t = self.tracking
        _check(0.0 <= t.track_low_thresh <= t.track_high_thresh <= 1.0,
               "tracking thresholds must satisfy 0 <= low <= high <= 1")
        _check(t.track_buffer_s > 0 and t.stale_timeout_s > 0, "tracking timeouts must be positive")

        c = self.counting
        _check(_is_points(c.line, exact=2), "counting.line must be two [x, y] points")
        _check(c.direction in {"right_to_left", "left_to_right", "top_to_bottom", "bottom_to_top", "any"},
               f"counting.direction '{c.direction}' is not supported")
        _check(c.anchor in {"center", "bottom_center"}, "counting.anchor must be center|bottom_center")

        b = self.belt
        _check(_is_points(b.roi, minimum=3), "belt.roi must contain at least 3 [x, y] points")
        _check(len(b.direction) == 2 and any(abs(v) > 0 for v in b.direction),
               "belt.direction must be a non-zero [dx, dy] vector")

        cal = self.calibration
        _check(cal.mode in {"pixel", "scale", "homography"}, "calibration.mode must be pixel|scale|homography")

        _check(self.object_speed.anchor in {"center", "bottom_center"},
               "object_speed.anchor must be center|bottom_center")
        _check(0 < self.object_speed.ema_alpha <= 1, "object_speed.ema_alpha must be in (0, 1]")
        _check(self.belt_speed.method in {"lk", "farneback"}, "belt_speed.method must be lk|farneback")
        _check(0 < self.belt_speed.ema_alpha <= 1, "belt_speed.ema_alpha must be in (0, 1]")
        _check(0 < self.preprocessing.motion_scale <= 1, "preprocessing.motion_scale must be in (0, 1]")


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _is_points(value: Any, exact: int | None = None, minimum: int | None = None) -> bool:
    if not isinstance(value, (list, tuple)):
        return False
    if exact is not None and len(value) != exact:
        return False
    if minimum is not None and len(value) < minimum:
        return False
    return all(isinstance(p, (list, tuple)) and len(p) == 2 for p in value)
