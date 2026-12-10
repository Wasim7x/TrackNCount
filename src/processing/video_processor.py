"""Video processing loop: source -> ConveyorMonitor -> annotated video / metrics / callbacks.

Handles everything around the per-frame pipeline: opening sources (files or webcams), accurate
timestamps, optional real-time pacing, FPS measurement, annotated-video export, per-frame
metrics CSV, run summary JSON and graceful error handling.
"""

from __future__ import annotations

import csv
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import numpy as np

from config.settings import Settings, resolve_path
from src.processing.pipeline import ConveyorMonitor
from src.processing.results import FrameResult, RunSummary
from src.speed.belt_speed import BeltStatus
from src.speed.calibration import Calibration
from src.utils.logger import get_logger
from src.utils.video_utils import VideoSource, open_video_writer

log = get_logger(__name__)


class VideoProcessor:
    """Runs the monitoring pipeline over a video source.

    Args:
        settings: Full configuration.
        source: Overrides ``settings.video.source`` (path or webcam index).
        detector: Optional pre-loaded detector to reuse (avoids reloading the model).
        calibration: Optional calibration overriding the configured one.
        save_video: Overrides ``settings.output.save_video``.
        output_path: Explicit annotated-video path.
    """

    def __init__(self, settings: Settings, source: str | int | None = None, detector: Any | None = None,
                 calibration: Calibration | None = None, save_video: bool | None = None,
                 output_path: str | Path | None = None) -> None:
        self.settings = settings
        src = settings.video.source if source is None else source
        if isinstance(src, str) and not src.strip().isdigit():
            src = str(resolve_path(src))
        self.video = VideoSource(src, settings.video.fps_override, settings.video.use_container_timestamps,
                                 settings.video.loop)
        self.metadata = self.video.open()
        self.monitor = ConveyorMonitor(settings, (self.metadata.width, self.metadata.height), self.metadata.fps,
                                       detector=detector, calibration=calibration)
        self.save_video = settings.output.save_video if save_video is None else save_video
        self.output_path = Path(output_path) if output_path else self._default_output_path()
        self.summary = RunSummary(source=str(src), speed_unit=self.monitor.calibration.speed_unit,
                                  calibration=self.monitor.calibration.status_label)
        self._writer: cv2.VideoWriter | None = None
        self._csv_file: Any = None
        self._csv: csv.DictWriter | None = None
        self._fps = 0.0

    # ------------------------------------------------------------------ outputs
    def _stem(self) -> str:
        src = self.metadata.source
        return f"webcam{src}" if self.metadata.is_live else Path(src).stem

    def _default_output_path(self) -> Path:
        out = self.settings.output
        directory = resolve_path(out.video_dir)
        assert directory is not None
        return directory / (out.filename or f"{self._stem()}_annotated.mp4")

    def _open_outputs(self) -> None:
        if self.save_video:
            self._writer, codec = open_video_writer(self.output_path, self.metadata.fps,
                                                    (self.metadata.width, self.metadata.height),
                                                    self.settings.output.codecs)
            self.summary.output_video = str(self.output_path)
            log.info("Writing annotated video to %s (codec %s)", self.output_path, codec)
        if self.settings.output.save_metrics:
            metrics_dir = resolve_path(self.settings.output.metrics_dir)
            assert metrics_dir is not None
            metrics_dir.mkdir(parents=True, exist_ok=True)
            path = metrics_dir / f"{self.output_path.stem}_metrics.csv"
            self._csv_file = open(path, "w", newline="", encoding="utf-8")
            self.summary.metrics_csv = str(path)

    def _write_metrics(self, result: FrameResult) -> None:
        if self._csv_file is None:
            return
        row = result.metrics_row()
        if self._csv is None:
            self._csv = csv.DictWriter(self._csv_file, fieldnames=list(row), extrasaction="ignore")
            self._csv.writeheader()
        self._csv.writerow(row)

    def _close_outputs(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
        self.video.release()

    # ------------------------------------------------------------------ main loop
    def frames(self, stop_event: threading.Event | None = None) -> Iterator[FrameResult]:
        """Process the source and yield a :class:`FrameResult` per frame.

        Consumers (CLI, dashboard) may stop early by setting ``stop_event`` or breaking out of
        the loop; outputs are always finalised.
        """
        cfg = self.settings
        self._open_outputs()
        belt_speeds: list[float] = []
        consecutive_errors = 0
        loops_seen = 0
        wall_start = time.perf_counter()
        first_ts: float | None = None
        last_loop_t = time.perf_counter()
        try:
            for packet in self.video:
                if stop_event is not None and stop_event.is_set():
                    log.info("Stop requested")
                    break
                if cfg.video.max_frames is not None and self.summary.frames_processed >= cfg.video.max_frames:
                    break
                if self.video.loop_count != loops_seen:
                    loops_seen = self.video.loop_count
                    self.monitor.on_stream_restart()
                if cfg.processing.realtime and not self.metadata.is_live:
                    first_ts = packet.timestamp if first_ts is None else first_ts
                    delay = (packet.timestamp - first_ts) - (time.perf_counter() - wall_start)
                    if delay > 0:
                        time.sleep(delay)
                try:
                    result = self.monitor.process(packet.image, packet.timestamp, packet.index,
                                                  annotate=True, fps=self._fps)
                    consecutive_errors = 0
                except (ValueError, RuntimeError, cv2.error) as exc:
                    self.summary.frame_errors += 1
                    consecutive_errors += 1
                    log.exception("Frame %d failed: %s", packet.index, exc)
                    if not cfg.processing.continue_on_error or \
                            consecutive_errors >= cfg.processing.max_consecutive_errors:
                        raise
                    continue

                now = time.perf_counter()
                inst = 1.0 / max(now - last_loop_t, 1e-6)
                last_loop_t = now
                self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
                result.fps = self._fps

                self.summary.frames_processed += 1
                self.summary.video_duration_s = packet.timestamp
                if result.belt.speed is not None:
                    belt_speeds.append(result.belt.speed)
                if result.belt.status is BeltStatus.STOPPED:
                    self.summary.frames_belt_stopped += 1
                for event in result.new_events:
                    if event.counted:
                        self.summary.count_events.append({"track_id": event.track_id, "frame": event.frame_index,
                                                          "timestamp_s": round(event.timestamp, 3)})
                if self._writer is not None and result.annotated is not None:
                    self._writer.write(result.annotated)
                self._write_metrics(result)
                yield result
        finally:
            self.summary.wall_time_s = time.perf_counter() - wall_start
            self._finalise_summary(belt_speeds)
            self._close_outputs()
            self.monitor.close()

    def run(self, on_frame: Callable[[FrameResult], None] | None = None,
            stop_event: threading.Event | None = None, show_window: bool | None = None) -> RunSummary:
        """Process the whole source; optionally call ``on_frame`` and show a preview window."""
        show = self.settings.processing.show_window if show_window is None else show_window
        for result in self.frames(stop_event):
            if on_frame is not None:
                on_frame(result)
            if show and result.annotated is not None:
                preview = cv2.resize(result.annotated, None, fx=0.6, fy=0.6)
                cv2.imshow("Conveyor Monitor (q to quit)", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if result.frame_index % 100 == 0:
                log.info("frame %d | t=%.2fs | count=%d | visible=%d | belt=%s %s | %.1f fps",
                         result.frame_index, result.timestamp, result.total_count, result.visible_count,
                         "--" if result.belt.speed is None else f"{result.belt.speed:.3g}",
                         result.speed_unit, result.fps)
        if show:
            cv2.destroyAllWindows()
        self.save_summary()
        return self.summary

    def _finalise_summary(self, belt_speeds: list[float]) -> None:
        s = self.summary
        mon = self.monitor
        s.total_count = mon.counter.total_count
        s.class_counts = dict(mon.counter.class_counts)
        s.reverse_crossings = mon.counter.reverse_crossings
        s.tracks_created = mon.tracker.total_tracks_created
        s.mean_fps = s.frames_processed / s.wall_time_s if s.wall_time_s > 0 else 0.0
        s.belt_stop_events = len(mon.belt_speed.stop_detector.stop_events)
        if belt_speeds:
            arr = np.asarray(belt_speeds)
            s.belt_speed_mean = float(arr.mean())
            s.belt_speed_min = float(arr.min())
            s.belt_speed_max = float(arr.max())

    def save_summary(self) -> Path | None:
        """Write the run summary JSON next to the metrics CSV."""
        if not self.settings.output.save_metrics:
            return None
        metrics_dir = resolve_path(self.settings.output.metrics_dir)
        assert metrics_dir is not None
        path = metrics_dir / f"{self.output_path.stem}_summary.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.summary.to_dict(), fh, indent=2)
        log.info("Summary written to %s", path)
        return path
