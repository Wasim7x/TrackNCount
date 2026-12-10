"""Command-line entry point: process a video and export the annotated result.

Examples::

    python main.py                                   # demo video from config/config.yaml
    python main.py --source data/other.mp4           # another file
    python main.py --source 0 --show --no-save       # webcam preview
    python main.py --calibration config/calibration_example.yaml --output outputs/annotated_videos/demo_m.mp4
"""

from __future__ import annotations

import argparse
import sys

from config.settings import ConfigError, Settings
from src.detection.detector import ModelLoadError
from src.processing.video_processor import VideoProcessor
from src.speed.calibration import Calibration, CalibrationError
from src.utils.logger import setup_logging
from src.utils.video_utils import VideoSourceError


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time conveyor belt monitoring (count, object speed, belt speed)")
    parser.add_argument("--config", default=None, help="YAML configuration (default: config/config.yaml)")
    parser.add_argument("--source", default=None, help="Video file path or webcam index (overrides config)")
    parser.add_argument("--calibration", default=None, help="Calibration YAML (overrides config)")
    parser.add_argument("--output", default=None, help="Annotated video output path")
    parser.add_argument("--no-save", action="store_true", help="Do not write the annotated video")
    parser.add_argument("--show", action="store_true", help="Show a live preview window")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    parser.add_argument("--device", default=None, help="Inference device: auto | cpu | cuda:0")
    parser.add_argument("--belt-method", choices=["lk", "farneback"], default=None, help="Belt speed method")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        settings = Settings.load(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    log = setup_logging(settings.output.log_level, settings.output.log_dir)
    if args.max_frames is not None:
        settings.video.max_frames = args.max_frames
    if args.device:
        settings.detection.device = args.device
    if args.belt_method:
        settings.belt_speed.method = args.belt_method

    try:
        calibration = Calibration.from_file(args.calibration) if args.calibration else None
        processor = VideoProcessor(settings, source=args.source, calibration=calibration,
                                   save_video=False if args.no_save else None, output_path=args.output)
        summary = processor.run(show_window=args.show or None)
    except (VideoSourceError, ModelLoadError, CalibrationError) as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.warning("Interrupted by user")
        return 130

    unit = summary.speed_unit
    log.info("=" * 70)
    log.info("Frames processed : %d (%.2f s of video) in %.1f s -> %.1f FPS", summary.frames_processed,
             summary.video_duration_s, summary.wall_time_s, summary.mean_fps)
    log.info("Objects counted  : %d %s (reverse crossings ignored: %d)", summary.total_count,
             summary.class_counts, summary.reverse_crossings)
    log.info("Tracks created   : %d", summary.tracks_created)
    if summary.belt_speed_mean is not None:
        log.info("Belt speed       : mean %.3f, min %.3f, max %.3f %s | stop events: %d",
                 summary.belt_speed_mean, summary.belt_speed_min, summary.belt_speed_max, unit,
                 summary.belt_stop_events)
    log.info("Calibration      : %s", summary.calibration)
    if summary.output_video:
        log.info("Annotated video  : %s", summary.output_video)
    if summary.metrics_csv:
        log.info("Per-frame metrics: %s", summary.metrics_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
