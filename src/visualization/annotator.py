"""Frame annotation: boxes, IDs, speeds, trails, counting line, belt ROI and a status panel."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

import cv2
import numpy as np

from config.settings import VisualizationConfig
from src.counting.object_counter import LineCounter
from src.speed.belt_speed import BeltStatus
from src.speed.calibration import Calibration
from src.tracking.object_tracker import TrackedObject
from src.utils.geometry import PointTransform, PolygonROI

if TYPE_CHECKING:
    from src.processing.results import FrameResult

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
GREEN, RED, AMBER, CYAN = (80, 220, 80), (60, 60, 235), (0, 190, 255), (255, 220, 0)
LINE_IDLE, LINE_HIT = (0, 215, 255), (80, 255, 80)
STATUS_COLORS = {BeltStatus.RUNNING: GREEN, BeltStatus.STOPPED: RED, BeltStatus.UNKNOWN: AMBER}


def id_color(track_id: int) -> tuple[int, int, int]:
    """Deterministic, well-separated BGR colour per track id."""
    hue = (track_id * 47) % 180
    hsv = np.uint8([[[hue, 200, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def format_speed(value: float | None, unit: str) -> str:
    """Format a speed with sensible precision for its unit."""
    if value is None:
        return "--"
    return f"{value:.0f} {unit}" if unit == "px/s" else f"{value:.3f} {unit}"


class Annotator:
    """Draws the monitoring overlay on a copy of each frame."""

    def __init__(self, config: VisualizationConfig, calibration: Calibration, roi: PolygonROI,
                 counter: LineCounter) -> None:
        self.config = config
        self.calibration = calibration
        self.roi = roi
        self.counter = counter
        self._last_count_ts: float | None = None

    # ------------------------------------------------------------------ primitives
    def _text(self, img: np.ndarray, text: str, org: tuple[int, int], scale: float, color=WHITE,
              thickness: int = 2, bg: tuple[int, int, int] | None = None) -> None:
        if bg is not None:
            (w, h), base = cv2.getTextSize(text, FONT, scale, thickness)
            x, y = org
            cv2.rectangle(img, (x - 3, y - h - 5), (x + w + 3, y + base + 1), bg, -1)
        cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)

    # ------------------------------------------------------------------ layers
    def _draw_roi(self, img: np.ndarray, to_current: PointTransform) -> None:
        poly = np.round(self.roi.transformed(to_current)).astype(np.int32)
        cv2.polylines(img, [poly], True, (200, 200, 200), 1, cv2.LINE_AA)

    def _draw_belt_vectors(self, img: np.ndarray, vectors: np.ndarray) -> None:
        for x0, y0, x1, y1 in vectors[::2]:
            p0 = (int(x0), int(y0))
            p1 = (int(x0 + 4 * (x1 - x0)), int(y0 + 4 * (y1 - y0)))  # exaggerated x4 for visibility
            cv2.line(img, p0, p1, CYAN, 1, cv2.LINE_AA)
            cv2.circle(img, p0, 2, CYAN, -1)

    def _draw_line(self, img: np.ndarray, to_current: PointTransform, timestamp: float) -> None:
        p = np.round(to_current(np.vstack([self.counter.p1, self.counter.p2]))).astype(int)
        hit = self._last_count_ts is not None and timestamp - self._last_count_ts < 0.6
        color = LINE_HIT if hit else LINE_IDLE
        cv2.line(img, tuple(p[0]), tuple(p[1]), BLACK, 7, cv2.LINE_AA)
        cv2.line(img, tuple(p[0]), tuple(p[1]), color, 4, cv2.LINE_AA)
        self._text(img, "COUNT LINE", (int(p[0][0]) - 70, int(p[0][1]) - 10), 0.6, BLACK, 2, bg=color)

    def _draw_tracks(self, img: np.ndarray, tracks: Iterable[TrackedObject], to_current: PointTransform,
                     unit: str) -> None:
        fs = 0.55 * self.config.font_scale / 0.8
        for t in tracks:
            color = GREEN if t.counted else id_color(t.track_id)
            x1, y1, x2, y2 = (int(v) for v in t.bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3 if t.counted else 2)
            if self.config.draw_trails and len(t.history) > 1:
                ref = t.trajectory(reference=True, n=self.config.trail_length)
                pts = np.round(to_current(ref)).astype(np.int32)
                cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, color, 2, cv2.LINE_AA)
            c = t.current_center
            cv2.circle(img, (int(c[0]), int(c[1])), 4, color, -1)
            speed = format_speed(t.speed if t.speed_valid else None, unit)
            label = f"#{t.track_id} {t.confidence:.2f}" + ("  COUNTED" if t.counted else "")
            self._text(img, label, (x1 + 3, max(18, y1 - 30)), fs, BLACK, 2, bg=color)
            self._text(img, speed, (x1 + 3, max(40, y1 - 8)), fs, BLACK, 2, bg=color)

    def _draw_panel(self, img: np.ndarray, r: "FrameResult") -> None:
        fs = self.config.font_scale
        unit = r.speed_unit
        belt = r.belt
        lines: list[tuple[str, tuple[int, int, int], float]] = [
            ("CONVEYOR MONITOR", WHITE, fs * 0.8),
            (f"TOTAL COUNT: {r.total_count}", GREEN, fs * 1.25),
            (f"Visible: {r.visible_count}   On line: {len(r.on_line)}", WHITE, fs * 0.75),
            (f"Belt: {format_speed(belt.speed, unit)}", STATUS_COLORS[belt.status], fs * 0.9),
            (f"Status: {belt.status.value}  ({belt.trend})", STATUS_COLORS[belt.status], fs * 0.75),
            (f"FPS: {r.fps:.1f}   t = {r.timestamp:.2f} s", WHITE, fs * 0.65),
        ]
        cal_color = GREEN if (r.calibration_metric and self.calibration.verified) else AMBER
        lines.append((r.calibration_label, cal_color, fs * 0.6))

        pad, gap = 14, 10
        sizes = [cv2.getTextSize(text, FONT, s, 2)[0] for text, _, s in lines]
        width = max(w for w, _ in sizes) + 2 * pad
        height = sum(h for _, h in sizes) + gap * (len(lines) - 1) + 2 * pad + 6
        x0, y0 = 12, 12
        roi = img[y0:y0 + height, x0:x0 + width]
        cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0, dst=roi)
        y = y0 + pad
        for (text, color, scale), (_, h) in zip(lines, sizes):
            y += h
            self._text(img, text, (x0 + pad, y), scale, color, 2)
            y += gap

    # ------------------------------------------------------------------ entry point
    def draw(self, frame: np.ndarray, result: "FrameResult", tracks: Iterable[TrackedObject],
             to_current: PointTransform) -> np.ndarray:
        """Return an annotated copy of ``frame``."""
        img = frame.copy()
        if any(e.counted for e in result.new_events):
            self._last_count_ts = result.timestamp
        if self.config.draw_belt_roi:
            self._draw_roi(img, to_current)
        if self.config.draw_belt_features and len(result.belt.vectors):
            self._draw_belt_vectors(img, result.belt.vectors)
        self._draw_line(img, to_current, result.timestamp)
        self._draw_tracks(img, tracks, to_current, result.speed_unit)
        if self.config.panel:
            self._draw_panel(img, result)
        return img
