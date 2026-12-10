"""Object detection with Ultralytics YOLO / YOLO-World.

The detector is deliberately independent of tracking, counting and speed estimation: it
turns a BGR frame into a :class:`DetectionBatch` and nothing else.

For the parcel footage a closed-set COCO model is useless (COCO has no box/parcel class), so
the default model is the open-vocabulary **YOLO-World v2** prompted with ``box / parcel /
package``. The prompt vocabulary is embedded once into a local checkpoint
(``detection.model_path``) so that CLIP is not required at run time.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config.settings import DetectionConfig, resolve_path
from src.utils.logger import get_logger
from src.utils.video_utils import validate_frame

log = get_logger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when the detection model cannot be built or loaded."""


@dataclass(frozen=True)
class Detection:
    """A single detection in image coordinates."""

    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @property
    def bottom_center(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, y2


class DetectionBatch:
    """Vectorised detections of one frame.

    Exposes ``xyxy``, ``xywh``, ``conf`` and ``cls`` arrays and boolean indexing, which is
    exactly the interface Ultralytics' ``BYTETracker.update`` expects, so detections can be
    passed to the tracker without depending on Ultralytics result objects.
    """

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray,
                 names: dict[int, str] | None = None) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        if not (len(self.xyxy) == len(self.conf) == len(self.cls)):
            raise ValueError("xyxy, conf and cls must have the same length")
        self.names: dict[int, str] = dict(names or {})

    @classmethod
    def empty(cls, names: dict[int, str] | None = None) -> "DetectionBatch":
        """A batch with no detections."""
        return cls(np.zeros((0, 4)), np.zeros(0), np.zeros(0), names)

    @property
    def xywh(self) -> np.ndarray:
        """Boxes as centre-x, centre-y, width, height."""
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1).astype(np.float32)

    @property
    def centers(self) -> np.ndarray:
        return self.xywh[:, :2]

    @property
    def bottom_centers(self) -> np.ndarray:
        return np.stack([(self.xyxy[:, 0] + self.xyxy[:, 2]) / 2, self.xyxy[:, 3]], axis=1)

    @property
    def areas(self) -> np.ndarray:
        return (self.xyxy[:, 2] - self.xyxy[:, 0]) * (self.xyxy[:, 3] - self.xyxy[:, 1])

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, index: Any) -> "DetectionBatch":
        return DetectionBatch(self.xyxy[index], self.conf[index], self.cls[index], self.names)

    def class_name(self, class_id: int) -> str:
        return self.names.get(int(class_id), str(int(class_id)))

    def to_list(self) -> list[Detection]:
        """Convert to a list of :class:`Detection` objects."""
        return [Detection(tuple(float(v) for v in box), float(c), int(k), self.class_name(int(k)))
                for box, c, k in zip(self.xyxy, self.conf, self.cls)]


def select_device(device: str) -> str:
    """Resolve ``auto`` to ``cuda:0`` when a CUDA GPU is available, else ``cpu``."""
    if device != "auto":
        return device
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover - torch is a hard dependency of ultralytics
        return "cpu"


class ObjectDetector:
    """YOLO-based detector returning :class:`DetectionBatch` objects.

    Args:
        config: Detection settings.
        model: Optional pre-built model object (anything with a ``predict`` method returning
            Ultralytics-style results). Used for dependency injection in tests; when omitted
            the model is loaded once from ``config.model_path``.
    """

    def __init__(self, config: DetectionConfig, model: Any | None = None) -> None:
        self.config = config
        self.device = select_device(config.device)
        self.half = bool(config.half and self.device.startswith("cuda"))
        self.model = model if model is not None else self._load_model()
        self.names: dict[int, str] = self._resolve_names()
        if model is None and config.warmup:
            self.detect(np.zeros((max(64, config.imgsz // 2), config.imgsz, 3), dtype=np.uint8))
        log.info("Detector ready on %s (half=%s), classes=%s", self.device, self.half,
                 sorted(set(self.names.values())))

    # ------------------------------------------------------------------ model loading
    def _load_model(self) -> Any:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise ModelLoadError("ultralytics is not installed (pip install -r requirements.txt)") from exc

        model_path = resolve_path(self.config.model_path)
        assert model_path is not None
        try:
            if not model_path.is_file():
                if not self.config.prompts:
                    # Closed-set weights: let Ultralytics download official weights by name.
                    log.info("Model %s not found locally; trying Ultralytics hub name", model_path.name)
                    return YOLO(model_path.name)
                self._build_open_vocabulary_model(model_path)
            return YOLO(str(model_path))
        except ModelLoadError:
            raise
        except Exception as exc:  # ultralytics raises many exception types
            raise ModelLoadError(f"Failed to load detection model '{model_path}': {exc}") from exc

    def _build_open_vocabulary_model(self, target: Path) -> None:
        """Embed the text prompts into a YOLO-World checkpoint saved at ``target`` (one-off)."""
        from ultralytics import YOLO

        base = resolve_path(self.config.base_model) if self.config.base_model else None
        if base is None:
            raise ModelLoadError("detection.base_model is required to build an open-vocabulary model")
        log.info("Building open-vocabulary model %s from %s with prompts %s", target, base.name,
                 self.config.prompts)
        base.parent.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(base) if base.is_file() else base.name)
        if not base.is_file():
            downloaded = Path(model.ckpt_path) if getattr(model, "ckpt_path", None) else None
            if downloaded and downloaded.is_file() and downloaded.resolve() != base.resolve():
                shutil.move(str(downloaded), str(base))
        model.set_classes(list(self.config.prompts or []))
        target.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(target))
        log.info("Saved prompt-embedded model to %s", target)

    def _resolve_names(self) -> dict[int, str]:
        model_names = getattr(self.model, "names", None) or {}
        if isinstance(model_names, (list, tuple)):
            model_names = dict(enumerate(model_names))
        if self.config.class_name:
            return {0: self.config.class_name}
        return {int(k): str(v) for k, v in model_names.items()}

    # ------------------------------------------------------------------ inference
    def preprocess(self, frame: np.ndarray, clahe: bool = False, clip_limit: float = 2.0) -> np.ndarray:
        """Optional photometric normalisation (CLAHE on the L channel) for difficult lighting.

        Resizing/letterboxing to ``imgsz`` is done inside Ultralytics, which keeps the returned
        boxes in original image coordinates.
        """
        if not clahe:
            return frame
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_chan = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(l_chan)
        return cv2.cvtColor(cv2.merge([l_chan, a_chan, b_chan]), cv2.COLOR_LAB2BGR)

    def detect(self, frame: np.ndarray) -> DetectionBatch:
        """Run detection on a BGR frame.

        Raises:
            ValueError: if ``frame`` is not a valid ``(H, W, 3)`` uint8 image.
        """
        validate_frame(frame)
        cfg = self.config
        results = self.model.predict(
            frame, conf=cfg.confidence, iou=cfg.iou, imgsz=cfg.imgsz, device=self.device,
            quantize=16 if self.half else None, agnostic_nms=cfg.agnostic_nms, max_det=cfg.max_detections,
            classes=cfg.classes, verbose=False)
        if not results:
            return DetectionBatch.empty(self.names)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return DetectionBatch.empty(self.names)

        xyxy = _to_numpy(boxes.xyxy)
        conf = _to_numpy(boxes.conf)
        cls = _to_numpy(boxes.cls)
        if cfg.class_name:
            cls = np.zeros_like(cls)
        batch = DetectionBatch(xyxy, conf, cls, self.names)
        if cfg.min_box_area > 0 and len(batch):
            batch = batch[batch.areas >= cfg.min_box_area]
        return batch


def _to_numpy(value: Any) -> np.ndarray:
    """Convert a torch tensor (any device) or array-like to a numpy array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)
