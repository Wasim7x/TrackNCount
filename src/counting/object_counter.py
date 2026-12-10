"""Line-crossing object counting.

The counter is independent of the detector and of ByteTrack: it consumes any objects that
expose ``track_id``, ``class_name`` and a trajectory point, so it can be unit-tested with plain
data.

Algorithm (per track):

1. Compute the signed distance of the track's point to the counting line.
2. Quantise it into a *side*: +1 / -1 when ``|distance| > hysteresis``, 0 inside the dead band.
3. A crossing is a change between the last non-zero side and a new opposite non-zero side,
   where the projection on the line lies within the segment.
4. The crossing is counted once per track id if its direction matches the configured one.

The dead band absorbs box jitter of objects that linger on the line, and the side memory means
an object that was first seen *after* the line (e.g. a new id after an identity switch) can
never be counted, which prevents duplicate counts.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Iterable, Protocol

import numpy as np

from src.utils.geometry import projection_parameter, segment_intersects_box, signed_distance_to_line

DIRECTION_VECTORS: dict[str, tuple[float, float]] = {
    "right_to_left": (-1.0, 0.0),
    "left_to_right": (1.0, 0.0),
    "top_to_bottom": (0.0, 1.0),
    "bottom_to_top": (0.0, -1.0),
}


class CountableTrack(Protocol):
    """Minimal interface the counter needs from a track."""

    track_id: int
    class_name: str
    counted: bool
    count_timestamp: float | None

    @property
    def ref_center(self) -> np.ndarray: ...

    @property
    def ref_bbox(self) -> np.ndarray: ...


@dataclass(frozen=True)
class CrossingEvent:
    """A counted (or rejected reverse) crossing of the counting line."""

    track_id: int
    class_name: str
    timestamp: float
    frame_index: int
    direction: int          # +1 = configured direction, -1 = reverse
    counted: bool


class LineCounter:
    """Counts objects whose trajectory crosses a virtual line in a given direction.

    Args:
        line: Two ``(x, y)`` endpoints (reference-frame coordinates).
        direction: ``right_to_left`` | ``left_to_right`` | ``top_to_bottom`` | ``bottom_to_top``
            | ``any``, or an explicit ``(dx, dy)`` motion vector.
        hysteresis: Half-width of the dead band around the line, in pixels.
        anchor: ``center`` or ``bottom_center`` of the reference bounding box.
        segment_tolerance: Allowed overshoot beyond the segment ends (fraction of its length).
        rate_window_s: Window used for the objects-per-minute rate.
    """

    def __init__(self, line: Iterable[Iterable[float]], direction: str | tuple[float, float] = "any",
                 hysteresis: float = 5.0, anchor: str = "center", segment_tolerance: float = 0.05,
                 rate_window_s: float = 60.0) -> None:
        pts = np.asarray(list(line), dtype=np.float64).reshape(-1, 2)
        if pts.shape != (2, 2) or np.allclose(pts[0], pts[1]):
            raise ValueError("Counting line must be two distinct points")
        self.p1, self.p2 = pts[0], pts[1]
        self.hysteresis = float(hysteresis)
        self.anchor = anchor
        self.segment_tolerance = segment_tolerance
        self.rate_window_s = rate_window_s
        self._expected_side_change = self._resolve_direction(direction)

        self._last_side: dict[int, int] = {}
        self.counted_ids: set[int] = set()
        self.class_counts: Counter[str] = Counter()
        self.events: list[CrossingEvent] = []
        self._count_times: deque[float] = deque()
        self.reverse_crossings = 0

    # ------------------------------------------------------------------ configuration
    def _resolve_direction(self, direction: str | tuple[float, float]) -> int:
        """Return the side change (+2 / -2) that counts, or 0 for any direction."""
        if isinstance(direction, str):
            if direction == "any":
                return 0
            if direction not in DIRECTION_VECTORS:
                raise ValueError(f"Unknown counting direction '{direction}'")
            vec = np.array(DIRECTION_VECTORS[direction])
        else:
            vec = np.asarray(direction, dtype=np.float64)
        # Moving by +vec changes the signed distance by sign(normal . vec).
        line_dir = self.p2 - self.p1
        normal = np.array([-line_dir[1], line_dir[0]])  # signed_distance increases along this
        dot = float(normal @ vec)
        if abs(dot) < 1e-9:
            raise ValueError("Counting direction is parallel to the counting line")
        return 2 if dot > 0 else -2

    # ------------------------------------------------------------------ core
    def _point(self, track: CountableTrack) -> np.ndarray:
        if self.anchor == "bottom_center":
            b = track.ref_bbox
            return np.array([(b[0] + b[2]) / 2.0, b[3]])
        return np.asarray(track.ref_center, dtype=np.float64)

    def update(self, tracks: Iterable[CountableTrack], timestamp: float,
               frame_index: int = -1) -> list[CrossingEvent]:
        """Process the current positions of visible tracks; returns new crossing events."""
        new_events: list[CrossingEvent] = []
        for track in tracks:
            point = self._point(track)
            dist = float(signed_distance_to_line(point, self.p1, self.p2)[0])
            side = 1 if dist > self.hysteresis else -1 if dist < -self.hysteresis else 0
            if side == 0:
                continue
            last = self._last_side.get(track.track_id)
            self._last_side[track.track_id] = side
            if last is None or last == side:
                continue
            t = float(projection_parameter(point, self.p1, self.p2)[0])
            if not (-self.segment_tolerance <= t <= 1 + self.segment_tolerance):
                continue
            change = side - last
            forward = self._expected_side_change == 0 or change == self._expected_side_change
            counted = forward and track.track_id not in self.counted_ids
            if counted:
                self.counted_ids.add(track.track_id)
                self.class_counts[track.class_name] += 1
                self._count_times.append(timestamp)
                track.counted = True
                track.count_timestamp = timestamp
            elif not forward:
                self.reverse_crossings += 1
            event = CrossingEvent(track.track_id, track.class_name, timestamp, frame_index,
                                  1 if forward else -1, counted)
            self.events.append(event)
            new_events.append(event)
        self._trim_rate_window(timestamp)
        return new_events

    def forget(self, track_ids: Iterable[int]) -> None:
        """Drop side memory of tracks that no longer exist (counted ids are kept)."""
        for tid in track_ids:
            self._last_side.pop(tid, None)

    # ------------------------------------------------------------------ statistics
    @property
    def total_count(self) -> int:
        return len(self.counted_ids)

    def objects_on_line(self, tracks: Iterable[CountableTrack]) -> list[int]:
        """Ids of tracks whose reference bounding box currently intersects the line."""
        return [t.track_id for t in tracks if segment_intersects_box(self.p1, self.p2, t.ref_bbox)]

    def _trim_rate_window(self, timestamp: float) -> None:
        while self._count_times and timestamp - self._count_times[0] > self.rate_window_s:
            self._count_times.popleft()

    def rate_per_minute(self, timestamp: float, elapsed_s: float) -> float | None:
        """Objects per minute over the rate window (or the elapsed time if shorter).

        Returns ``None`` until at least 5 seconds have elapsed (a rate would be meaningless).
        """
        window = min(self.rate_window_s, elapsed_s)
        if window < 5.0:
            return None
        self._trim_rate_window(timestamp)
        return len(self._count_times) * 60.0 / window

    def reset(self) -> None:
        """Clear all counts and memory."""
        self._last_side.clear()
        self.counted_ids.clear()
        self.class_counts.clear()
        self.events.clear()
        self._count_times.clear()
        self.reverse_crossings = 0
