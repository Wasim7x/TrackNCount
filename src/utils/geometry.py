"""Small geometry helpers shared by counting, ROI filtering and visualisation."""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

PointTransform = Callable[[np.ndarray], np.ndarray]


def as_points(points: np.ndarray | list | tuple) -> np.ndarray:
    """Return ``points`` as a float64 ``(N, 2)`` array (a single point becomes ``(1, 2)``)."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) points, got shape {arr.shape}")
    return arr


def apply_homogeneous(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 3x3 projective/affine matrix to ``(N, 2)`` points."""
    pts = as_points(points)
    if len(pts) == 0:
        return pts.copy()
    homo = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(matrix, dtype=np.float64).T
    w = homo[:, 2:3]
    w[np.abs(w) < 1e-12] = 1e-12
    return homo[:, :2] / w


def box_points(bbox: np.ndarray) -> np.ndarray:
    """Return the four corners of an ``x1, y1, x2, y2`` box as ``(4, 2)``."""
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)


def transform_box(bbox: np.ndarray, transform: PointTransform | None) -> np.ndarray:
    """Axis-aligned bounding box of a transformed box (identity if ``transform`` is None)."""
    if transform is None:
        return np.asarray(bbox[:4], dtype=np.float64).copy()
    pts = transform(box_points(bbox))
    return np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()])


def signed_distance_to_line(points: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Signed perpendicular distance of points to the infinite line p1->p2.

    Positive values lie on the left of the direction p1->p2 (image coordinates, y down).
    """
    pts = as_points(points)
    d = np.asarray(p2, float) - np.asarray(p1, float)
    norm = np.hypot(*d)
    if norm < 1e-9:
        raise ValueError("Degenerate line: endpoints coincide")
    rel = pts - np.asarray(p1, float)
    return (d[0] * rel[:, 1] - d[1] * rel[:, 0]) / norm


def projection_parameter(points: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Position of the orthogonal projection on segment p1->p2 (0 at p1, 1 at p2)."""
    pts = as_points(points)
    d = np.asarray(p2, float) - np.asarray(p1, float)
    return (pts - np.asarray(p1, float)) @ d / float(d @ d)


def segment_intersects_box(p1: np.ndarray, p2: np.ndarray, bbox: np.ndarray) -> bool:
    """True if the segment p1-p2 intersects the axis-aligned box ``x1, y1, x2, y2``."""
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    # Liang-Barsky clipping.
    p = np.asarray(p1, float)
    d = np.asarray(p2, float) - p
    t0, t1 = 0.0, 1.0
    for denom, num in ((-d[0], p[0] - x1), (d[0], x2 - p[0]), (-d[1], p[1] - y1), (d[1], y2 - p[1])):
        if abs(denom) < 1e-12:
            if num < 0:
                return False
            continue
        t = num / denom
        if denom < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True


class PolygonROI:
    """A polygonal region of interest defined in reference-frame coordinates."""

    def __init__(self, points: list | np.ndarray) -> None:
        pts = as_points(points)
        if len(pts) < 3:
            raise ValueError("A polygon ROI needs at least 3 points")
        self.points = pts
        self._contour = pts.astype(np.float32).reshape(-1, 1, 2)

    def contains(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Boolean mask: points inside the polygon or within ``margin`` px of it."""
        pts = as_points(points)
        return np.array([cv2.pointPolygonTest(self._contour, (float(x), float(y)), True) >= -margin
                         for x, y in pts], dtype=bool)

    def transformed(self, transform: PointTransform | None) -> np.ndarray:
        """Polygon vertices mapped through ``transform`` (e.g. reference -> current frame)."""
        return self.points.copy() if transform is None else transform(self.points)

    def mask(self, shape: tuple[int, int], transform: PointTransform | None = None,
             scale: float = 1.0, erode: int = 0, dilate: int = 0) -> np.ndarray:
        """Rasterise the polygon into a uint8 mask of ``shape`` (H, W).

        Args:
            shape: Output mask size.
            transform: Optional mapping of the vertices into the target frame.
            scale: Multiplier applied after the transform (for downscaled images).
            erode: Erosion radius in output pixels.
            dilate: Dilation radius in output pixels.
        """
        mask = np.zeros(shape[:2], dtype=np.uint8)
        poly = np.round(self.transformed(transform) * scale).astype(np.int32)
        cv2.fillPoly(mask, [poly], 255)
        # Rectangular (separable) kernels are ~20x faster than elliptical ones at this size.
        if erode > 0:
            mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * erode + 1,) * 2))
        if dilate > 0:
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * dilate + 1,) * 2))
        return mask

    def bounding_rect(self, transform: PointTransform | None = None, scale: float = 1.0,
                      pad: int = 0, shape: tuple[int, int] | None = None) -> tuple[int, int, int, int]:
        """Integer ``x0, y0, x1, y1`` bounds of the (transformed, scaled) polygon, clipped to ``shape``."""
        pts = self.transformed(transform) * scale
        x0, y0 = np.floor(pts.min(axis=0)).astype(int) - pad
        x1, y1 = np.ceil(pts.max(axis=0)).astype(int) + pad + 1
        if shape is not None:
            h, w = shape[:2]
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        return int(x0), int(y0), int(x1), int(y1)

    @property
    def centroid(self) -> np.ndarray:
        """Mean of the polygon vertices."""
        return self.points.mean(axis=0)


def boxes_mask(shape: tuple[int, int], boxes: np.ndarray, scale: float = 1.0,
               margin: float = 0.0) -> np.ndarray:
    """uint8 mask with 255 inside every (scaled, enlarged) ``x1, y1, x2, y2`` box."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    h, w = shape[:2]
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=np.float64).reshape(-1, 4):
        a = (int(max(0, (x1 - margin) * scale)), int(max(0, (y1 - margin) * scale)))
        b = (int(min(w - 1, (x2 + margin) * scale)), int(min(h - 1, (y2 + margin) * scale)))
        if b[0] > a[0] and b[1] > a[1]:
            cv2.rectangle(mask, a, b, 255, -1)
    return mask
