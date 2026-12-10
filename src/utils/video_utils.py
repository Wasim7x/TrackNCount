"""Video input/output helpers: robust sources with accurate timestamps and safe writers."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from src.utils.logger import get_logger

log = get_logger(__name__)

SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg", ".webm"})


class VideoSourceError(RuntimeError):
    """Raised when a video source cannot be opened or read."""


@dataclass(frozen=True)
class VideoMetadata:
    """Static properties of an opened video source."""

    source: str
    width: int
    height: int
    fps: float
    frame_count: int | None
    is_live: bool

    @property
    def duration_s(self) -> float | None:
        """Duration in seconds for files with a known frame count."""
        if self.frame_count and self.fps > 0:
            return self.frame_count / self.fps
        return None


@dataclass
class FramePacket:
    """One decoded frame with its index and timestamp (seconds since stream start)."""

    index: int
    timestamp: float
    image: np.ndarray


def parse_source(source: str | int) -> str | int:
    """Interpret ``"0"``/``0`` as a webcam index, anything else as a file path."""
    if isinstance(source, int):
        return source
    text = str(source).strip()
    return int(text) if text.isdigit() else text


class VideoSource:
    """Sequential frame reader for video files and webcams.

    File timestamps come from the decoder (``CAP_PROP_POS_MSEC``) when they are monotonic,
    otherwise from ``index / fps``. Live sources use a monotonic wall clock, so all downstream
    speed computations use real elapsed time rather than an assumed frame interval.
    """

    def __init__(self, source: str | int, fps_override: float | None = None,
                 use_container_timestamps: bool = True, loop: bool = False) -> None:
        self.source = parse_source(source)
        self.fps_override = fps_override
        self.use_container_timestamps = use_container_timestamps
        self.loop = loop
        self._cap: cv2.VideoCapture | None = None
        self._index = 0
        self._last_ts = -1.0
        self._t0: float | None = None
        self._loop_offset = 0.0
        self.loop_count = 0
        self.metadata: VideoMetadata | None = None

    # ------------------------------------------------------------------ lifecycle
    def open(self) -> VideoMetadata:
        """Open the source and return its metadata.

        Raises:
            VideoSourceError: if the path does not exist, the format is unsupported or
                OpenCV cannot decode it.
        """
        is_live = isinstance(self.source, int)
        if not is_live:
            path = Path(self.source)
            if not path.is_file():
                raise VideoSourceError(f"Video file not found: {path}")
            if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
                raise VideoSourceError(
                    f"Unsupported video format '{path.suffix}'. Supported: "
                    f"{', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}")
            cap = cv2.VideoCapture(str(path))
        else:
            cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            cap.release()
            raise VideoSourceError(f"OpenCV could not open video source: {self.source}")

        ok, probe = cap.read()
        if not ok or probe is None:
            cap.release()
            raise VideoSourceError(f"Video source returned no frames: {self.source}")
        if not is_live:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        fps = float(self.fps_override or cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 1e-3 or fps > 1000:
            log.warning("Source reports invalid FPS (%.3f); assuming 30 fps", fps)
            fps = 30.0
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_live else None
        self._cap = cap
        self.metadata = VideoMetadata(source=str(self.source), width=probe.shape[1], height=probe.shape[0],
                                      fps=fps, frame_count=count if count and count > 0 else None,
                                      is_live=is_live)
        log.info("Opened %s: %dx%d @ %.2f fps, %s frames", self.source, probe.shape[1], probe.shape[0], fps,
                 count if count else "live")
        return self.metadata

    def release(self) -> None:
        """Release the underlying capture device."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoSource":
        if self._cap is None:
            self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()

    # ------------------------------------------------------------------ reading
    def read(self) -> FramePacket | None:
        """Read the next frame; returns ``None`` at end of stream."""
        if self._cap is None or self.metadata is None:
            raise VideoSourceError("Video source is not open")
        ok, frame = self._cap.read()
        if (not ok or frame is None) and self.loop and not self.metadata.is_live:
            self._loop_offset = self._last_ts + 1.0 / self.metadata.fps
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.loop_count += 1
            ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        ts = self._timestamp()
        packet = FramePacket(index=self._index, timestamp=ts, image=frame)
        self._index += 1
        self._last_ts = ts
        return packet

    def _timestamp(self) -> float:
        assert self.metadata is not None and self._cap is not None
        if self.metadata.is_live:
            now = time.monotonic()
            if self._t0 is None:
                self._t0 = now
            return now - self._t0
        fallback = self._index / self.metadata.fps
        if self.use_container_timestamps and not self.fps_override:
            ts = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 + self._loop_offset
            if np.isfinite(ts) and ts > self._last_ts:
                return ts
        return max(fallback, self._last_ts + 1e-6)

    def __iter__(self) -> Iterator[FramePacket]:
        while True:
            packet = self.read()
            if packet is None:
                return
            yield packet


def open_video_writer(path: str | Path, fps: float, size: tuple[int, int],
                      codecs: list[str] | tuple[str, ...] = ("avc1", "mp4v")) -> tuple[cv2.VideoWriter, str]:
    """Create a ``cv2.VideoWriter`` trying each FourCC in ``codecs`` until one opens.

    Returns:
        The writer and the FourCC that worked.

    Raises:
        VideoSourceError: if no codec could be opened.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    for codec in codecs:
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter.fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise VideoSourceError(f"Could not open a video writer for {out} with codecs {list(codecs)}")


def validate_frame(frame: object) -> np.ndarray:
    """Return ``frame`` if it is a non-empty 3-channel uint8 image, else raise ``ValueError``."""
    if not isinstance(frame, np.ndarray):
        raise ValueError(f"Frame must be a numpy array, got {type(frame).__name__}")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] < 2 or frame.shape[1] < 2:
        raise ValueError(f"Frame must have shape (H, W, 3), got {frame.shape}")
    if frame.dtype != np.uint8:
        raise ValueError(f"Frame dtype must be uint8, got {frame.dtype}")
    return frame
