"""Pixel -> world calibration of the belt plane.

Three modes are supported:

``pixel``
    No physical calibration. Positions stay in (stabilised) reference-frame pixels and every
    speed is reported in **px/s**. This is the honest default when the footage contains no
    object of known size.
``scale``
    A single pixels-per-metre factor. Only valid for a camera looking (nearly) perpendicular
    onto a planar belt, where perspective foreshortening is negligible.
``homography``
    A 3x3 projective mapping from reference-frame pixels to belt-plane metres estimated from
    >= 4 point correspondences. Correct for oblique cameras with strong perspective, as long as
    the measured points lie on the belt plane.

All positions are mapped *after* camera-motion compensation, i.e. calibration points must be
picked on the reference (first) frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from config.settings import CalibrationConfig, resolve_path
from src.utils.geometry import apply_homogeneous, as_points
from src.utils.logger import get_logger

log = get_logger(__name__)


class CalibrationError(ValueError):
    """Raised for missing or inconsistent calibration data."""


class CalibrationMode(str, Enum):
    PIXEL = "pixel"
    SCALE = "scale"
    HOMOGRAPHY = "homography"


def pixels_per_metre_from_reference(p1: tuple[float, float], p2: tuple[float, float],
                                    distance_m: float) -> float:
    """Pixels-per-metre factor from two image points a known distance apart."""
    if distance_m <= 0:
        raise CalibrationError("Reference distance must be positive")
    px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    if px < 1e-6:
        raise CalibrationError("Reference points coincide")
    return px / distance_m


def compute_homography(image_points: np.ndarray | list, world_points: np.ndarray | list) -> np.ndarray:
    """Image -> world homography from >= 4 non-degenerate correspondences."""
    img = as_points(image_points).astype(np.float64)
    wld = as_points(world_points).astype(np.float64)
    if len(img) != len(wld):
        raise CalibrationError("image_points and world_points must have the same length")
    if len(img) < 4:
        raise CalibrationError("A homography needs at least 4 point correspondences")
    method = 0 if len(img) == 4 else cv2.RANSAC
    H, _ = cv2.findHomography(img, wld, method, 0.01)
    if H is None or not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-15:
        raise CalibrationError("Degenerate point configuration: homography could not be estimated")
    return H


@dataclass
class Calibration:
    """Maps reference-frame pixel coordinates onto belt-plane coordinates."""

    mode: CalibrationMode = CalibrationMode.PIXEL
    pixels_per_metre: float | None = None
    homography: np.ndarray | None = None
    image_points: np.ndarray | None = None
    world_points: np.ndarray | None = None
    verified: bool = False
    notes: str = ""
    source: str = "config"
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ factories
    @classmethod
    def pixel(cls) -> "Calibration":
        """Uncalibrated (pixel) mode."""
        return cls(CalibrationMode.PIXEL, notes="Uncalibrated: speeds in pixels per second.")

    @classmethod
    def from_scale(cls, pixels_per_metre: float, verified: bool = False, notes: str = "") -> "Calibration":
        if pixels_per_metre is None or pixels_per_metre <= 0:
            raise CalibrationError("pixels_per_metre must be a positive number")
        return cls(CalibrationMode.SCALE, pixels_per_metre=float(pixels_per_metre), verified=verified, notes=notes)

    @classmethod
    def from_points(cls, image_points: Any, world_points: Any, verified: bool = False,
                    notes: str = "") -> "Calibration":
        img, wld = as_points(image_points), as_points(world_points)
        return cls(CalibrationMode.HOMOGRAPHY, homography=compute_homography(img, wld), image_points=img,
                   world_points=wld, verified=verified, notes=notes)

    @classmethod
    def from_dict(cls, data: dict[str, Any], source: str = "config") -> "Calibration":
        """Build from a mapping with the keys used in ``config.yaml`` / calibration files."""
        try:
            mode = CalibrationMode(str(data.get("mode", "pixel")).lower())
        except ValueError as exc:
            raise CalibrationError(f"Unknown calibration mode: {data.get('mode')}") from exc
        verified = bool(data.get("verified", False))
        notes = str(data.get("notes", "") or "")
        if mode is CalibrationMode.PIXEL:
            cal = cls.pixel()
        elif mode is CalibrationMode.SCALE:
            cal = cls.from_scale(data.get("pixels_per_metre"), verified, notes)
        else:
            if not data.get("image_points") or not data.get("world_points"):
                raise CalibrationError("Homography calibration requires image_points and world_points")
            cal = cls.from_points(data["image_points"], data["world_points"], verified, notes)
        cal.source = source
        cal.metadata = {k: v for k, v in data.items()
                        if k not in {"mode", "pixels_per_metre", "image_points", "world_points", "verified", "notes"}}
        return cal

    @classmethod
    def from_file(cls, path: str | Path) -> "Calibration":
        """Load a calibration YAML written by ``tools/calibrate.py``."""
        p = resolve_path(path)
        if p is None or not p.is_file():
            raise CalibrationError(f"Calibration file not found: {path}")
        with open(p, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if "calibration" in data and isinstance(data["calibration"], dict):
            data = data["calibration"]
        return cls.from_dict(data, source=str(p))

    @classmethod
    def from_config(cls, config: CalibrationConfig) -> "Calibration":
        """Build from the YAML section; a referenced calibration file takes precedence.

        Missing or invalid calibration data falls back to pixel mode with a warning instead of
        aborting, so the pipeline keeps running and clearly reports px/s.
        """
        try:
            if config.file:
                return cls.from_file(config.file)
            return cls.from_dict({
                "mode": config.mode, "pixels_per_metre": config.pixels_per_metre,
                "image_points": config.image_points, "world_points": config.world_points,
                "verified": config.verified, "notes": config.notes})
        except CalibrationError as exc:
            log.warning("Calibration unavailable (%s) - falling back to PIXEL mode (px/s)", exc)
            cal = cls.pixel()
            cal.notes = f"Calibration fallback: {exc}"
            return cal

    # ------------------------------------------------------------------ properties
    @property
    def is_metric(self) -> bool:
        return self.mode is not CalibrationMode.PIXEL

    @property
    def distance_unit(self) -> str:
        return "m" if self.is_metric else "px"

    @property
    def speed_unit(self) -> str:
        return "m/s" if self.is_metric else "px/s"

    @property
    def status_label(self) -> str:
        """Human readable calibration status for overlays and the dashboard."""
        if not self.is_metric:
            return "PIXEL MODE (uncalibrated, px/s)"
        state = "verified" if self.verified else "UNVERIFIED"
        return f"{self.mode.value.upper()} calibration ({state}, m/s)"

    # ------------------------------------------------------------------ mapping
    def to_world(self, points: np.ndarray | list | tuple) -> np.ndarray:
        """Map reference-frame pixel points ``(N, 2)`` to belt-plane coordinates."""
        pts = as_points(points)
        if self.mode is CalibrationMode.PIXEL:
            return pts.copy()
        if self.mode is CalibrationMode.SCALE:
            assert self.pixels_per_metre is not None
            return pts / self.pixels_per_metre
        assert self.homography is not None
        return apply_homogeneous(self.homography, pts)

    def to_image(self, world_points: np.ndarray | list | tuple) -> np.ndarray:
        """Inverse mapping (belt-plane -> reference-frame pixels)."""
        pts = as_points(world_points)
        if self.mode is CalibrationMode.PIXEL:
            return pts.copy()
        if self.mode is CalibrationMode.SCALE:
            assert self.pixels_per_metre is not None
            return pts * self.pixels_per_metre
        assert self.homography is not None
        return apply_homogeneous(np.linalg.inv(self.homography), pts)

    def direction_in_world(self, image_point: np.ndarray, image_direction: np.ndarray,
                           step_px: float = 20.0) -> np.ndarray:
        """Unit vector in world coordinates of an image direction at ``image_point``."""
        p = np.asarray(image_point, float).reshape(2)
        d = np.asarray(image_direction, float).reshape(2)
        d = d / np.linalg.norm(d)
        w = self.to_world(np.vstack([p, p + step_px * d]))
        v = w[1] - w[0]
        n = np.linalg.norm(v)
        if n < 1e-12:
            raise CalibrationError("Belt direction maps to a zero vector")
        return v / n

    def reprojection_error(self) -> float | None:
        """Mean world-space error of the homography on its own correspondences (metres)."""
        if self.mode is not CalibrationMode.HOMOGRAPHY or self.image_points is None:
            return None
        mapped = self.to_world(self.image_points)
        return float(np.mean(np.linalg.norm(mapped - self.world_points, axis=1)))

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"mode": self.mode.value, "verified": self.verified, "notes": self.notes}
        if self.mode is CalibrationMode.SCALE:
            data["pixels_per_metre"] = self.pixels_per_metre
        if self.mode is CalibrationMode.HOMOGRAPHY:
            data["image_points"] = np.round(self.image_points, 2).tolist()
            data["world_points"] = np.round(self.world_points, 4).tolist()
        data.update(self.metadata)
        return data

    def save(self, path: str | Path) -> Path:
        """Write the calibration to a YAML file usable via ``calibration.file``."""
        p = resolve_path(path)
        assert p is not None
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)
        return p
