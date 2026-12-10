# TrackNCount

Real-time conveyor belt monitoring from a single camera video.

## 1. Project Introduction

TrackNCount reads a video of a conveyor belt (a video file or a webcam) and shows three live numbers on every frame:

1. **Object count**: how many objects have crossed a counting line.
2. **Object speed**: the speed of each object on the belt.
3. **Belt speed**: the speed of the belt surface, with a status of `RUNNING`, `STOPPED`.

**Problem it solves.** A factory or depot often already has a camera watching its conveyor. This project gets the count and speeds from that video alone, with no sensors on the belt. It is built for real footage: mixed parcel types, uneven spacing, parcels touching each other, a camera that is not perfectly still, and a belt with very little texture.

**Main features**

- Parcel detection with an open-vocabulary YOLO-World model, using text prompts instead of custom training.
- Object tracking with ByteTrack, so each object keeps one ID.
- A line-crossing counter that counts each object only once.
- Speed of each object and of the belt, with stop detection.
- Camera-motion compensation for shaky or drifting footage.
- An annotated output video, per-frame metrics (CSV) and a run summary (JSON).
- All settings in one YAML file.

> Speeds are in **pixels per second (px/s)** by default, because the demo video has no object of known size to calibrate against. A calibration file can switch the output to m/s (see `--calibration` in [How to Run](#6-how-to-run)).

## 2. Project Architecture

Each frame goes through the same steps:

1. **Input:** frames are read from a video file or webcam, with real timestamps.
2. **Preprocessing:** a colour frame is prepared for the detector, and a smaller grayscale frame for motion analysis.
3. **Detection:** YOLO-World finds parcels. Only detections on the belt area are kept.
4. **Camera motion and belt speed:** these run on a separate thread while detection runs.
   - Camera motion maps every frame back to the first frame, so camera movement does not affect the results.
   - Belt speed is measured by tracking small marks on the belt surface, with parcels masked out.
5. **Tracking:** ByteTrack links detections across frames and gives each object an ID.
6. **Counting and object speed:** an object is counted when it crosses the counting line. Its speed is fitted from its recent positions.
7. **Output:** the frame is annotated and written to the output video, and the metrics are saved to CSV, JSON and a log file.

```mermaid
flowchart TD
    A["Video file or webcam"] --> B["VideoSource: frames + timestamps"]
    B --> C["Preprocessing"]
    C --> D["Detection: YOLO-World"]
    C --> E["Camera motion compensation"]
    E --> F["Belt speed: optical flow on belt surface"]
    D --> G["Keep detections on the belt"]
    E --> G
    G --> H["Tracking: ByteTrack"]
    H --> I["Line counter: object count"]
    H --> J["Object speed"]
    I --> K["Frame result"]
    J --> K
    F --> K
    K --> L["Annotated video, metrics CSV, summary JSON, log"]
```

**Main components**

| Component | File | Role |
|---|---|---|
| Entry point | `main.py` | Reads command-line options, runs the processor, prints the summary |
| Settings | `config/settings.py` | Loads and checks the YAML configuration |
| Video loop | `src/processing/video_processor.py` | Reads the video, runs the pipeline on each frame, writes the outputs |
| Pipeline | `src/processing/pipeline.py` | Runs all stages on one frame |
| Detector | `src/detection/detector.py` | Runs YOLO-World; builds the prompt model if it is missing |
| Camera motion | `src/processing/camera_motion.py` | Compensates for camera shake and drift |
| Tracker | `src/tracking/object_tracker.py` | ByteTrack wrapper that keeps each object's history |
| Counter | `src/counting/object_counter.py` | Counts objects crossing the line, once per ID |
| Object speed | `src/speed/object_speed.py` | Speed of each tracked object |
| Belt speed | `src/speed/belt_speed.py` | Belt speed, stop detection and trend |
| Calibration | `src/speed/calibration.py` | Converts pixels to metres (optional) |
| Annotator | `src/visualization/annotator.py` | Draws boxes, IDs, speeds, the count line and the status panel |

## 3. Technologies Used

| Technology | Version used | Purpose |
|---|---|---|
| Python | 3.14.6 | Programming language |
| Ultralytics | 8.4.231 | Runs the YOLO-World detector and provides the ByteTrack tracker |
| YOLO-World v2-M | `yolov8m-worldv2.pt` | Open-vocabulary detector, prompted with `box, parcel, package, bag, plastic bag, sack` |
| CLIP (Ultralytics fork) | 1.0 | Encodes the text prompts once, when the prompt model is built (not used while the project runs) |
| PyTorch / torchvision | 2.11.0 / 0.26.0 (CUDA 12.8 build) | Runs the model on the GPU, or on the CPU if there is no GPU |
| OpenCV (`opencv-python`) | 5.1.0.95 | Video reading and writing, optical flow, camera-motion estimation, drawing |
| NumPy | 2.5.4 | Geometry and number crunching |
| PyYAML | 6.0.4 | Reads the configuration and calibration files |
| lap | 0.5.14 | Matching step used by the ByteTrack tracker |

## 4. Project Structure

```
TrackNCount/
├── main.py                     Command-line entry point
├── config/
│   ├── config.yaml             Default config (set up for data/4156510-hd_1920_1080_30fps.mp4)
│   ├── config_5903898.yaml     Config for the demo video data/5903898-hd_1920_1080_30fps.mp4
│   └── settings.py             Loads and checks the YAML settings
├── src/
│   ├── detection/              Parcel detector (YOLO-World)
│   ├── tracking/               Object tracker (ByteTrack)
│   ├── counting/               Line-crossing counter
│   ├── speed/                  Object speed, belt speed, calibration
│   ├── processing/             Video loop, per-frame pipeline, camera motion, result classes
│   ├── visualization/          Drawing the overlay on each frame
│   └── utils/                  Geometry, video input/output, logging helpers
├── models/                     Model weights (download from Google Drive, see section 7)
├── data/                       Input videos (create this folder; see section 7)
├── weights/clip/               CLIP weights, only used when the prompt model is built
├── outputs/                    Created automatically: annotated videos, metrics, logs
├── docs/video_analysis.md      Analysis of the demo video and why the pipeline is designed this way
└── PROJECT_DOCUMENTATION.md    Detailed project documentation
```

`data/`, the model files and `outputs/` are not stored in the Git repository. Get them from the Google Drive folder (section 7).

## 5. Installation and Setup

**Step 1: Clone the repository**

```bash
git clone https://github.com/Wasim7x/TrackNCount.git
cd TrackNCount
```

**Step 2: Create and activate a virtual environment**

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

**Step 3: Install the dependencies**

The project has no `requirements.txt`. Install these packages (the versions used during development):

```bash
# PyTorch with CUDA 12.8 (NVIDIA GPU)
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

# Other libraries
pip install ultralytics==8.4.231 opencv-python==5.1.0.95 numpy==2.5.4 pyyaml==6.0.4 lap==0.5.14
```

No NVIDIA GPU? Install `torch` and `torchvision` with plain `pip install` instead. The project automatically uses the CPU when no GPU is found, but it runs slower.

CLIP is only needed if the prompt model (`models/parcel_yoloworld_v2m_bags.pt`) has to be rebuilt:

```bash
pip install git+https://github.com/ultralytics/CLIP.git
```

**Step 4: Environment variables**

None are needed. All settings are in the YAML files in `config/`.

**Step 5: Set up the models**

The detector settings in `config/config_5903898.yaml` and `config/config.yaml` expect these files:

| File | Purpose |
|---|---|
| `models/parcel_yoloworld_v2m_bags.pt` | The model used at run time (YOLO-World v2-M with the prompts built in) |
| `models/yolov8m-worldv2.pt` | Base YOLO-World v2-M model, only needed to build the file above |

You can set them up in two ways:

- **Option A (recommended):** download the model weights from the Google Drive folder (section 7) and put them in `models/` with the file names above.
- **Option B:** if `models/parcel_yoloworld_v2m_bags.pt` is missing, the project builds it automatically on the first run. This needs an internet connection and the CLIP package. If the base model `models/yolov8m-worldv2.pt` is also missing, Ultralytics downloads it first. Ultralytics downloads the CLIP weights to its weights folder; in this project that is `weights/clip/`.

## 6. How to Run

Run the commands from the project root folder.

**Run the demo video**

```bash
python main.py --config config/config_5903898.yaml
```

This needs the video at `data/5903898-hd_1920_1080_30fps.mp4`.

`python main.py` with no `--config` uses `config/config.yaml`, which expects `data/4156510-hd_1920_1080_30fps.mp4`. Put that video in `data/` first, or the program stops with "Video file not found". This file writes its video path with a Windows backslash (`data\...`). On Linux or macOS, pass the path with `--source data/4156510-hd_1920_1080_30fps.mp4`.

**Other useful commands**

```bash
# Show a live preview window (press q to stop)
python main.py --config config/config_5903898.yaml --show

# Quick test on the first 100 frames
python main.py --config config/config_5903898.yaml --max-frames 100

# Run on the CPU
python main.py --config config/config_5903898.yaml --device cpu

# Use a webcam, preview only, no video saved
python main.py --source 0 --show --no-save
```

**All options**

| Option | Description |
|---|---|
| `--config` | YAML configuration file (default: `config/config.yaml`) |
| `--source` | Video file path or webcam index (overrides the config) |
| `--calibration` | Calibration YAML file, to get speeds in m/s |
| `--output` | Path for the annotated video |
| `--no-save` | Do not save the annotated video |
| `--show` | Show a live preview window |
| `--max-frames` | Stop after N frames |
| `--device` | `auto`, `cpu` or `cuda:0` |
| `--belt-method` | Belt speed method: `lk` (default) or `farneback` |

**What happens when you run it**

1. The video opens, and its resolution, frame rate and frame count are logged.
2. The detector loads. If the prompt model is missing, it is built first.
3. Every frame is processed. A progress line is logged every 100 frames.
4. At the end, the summary is printed and all output files are saved.

**Using your own video**

The belt area, counting line and direction in each config file were set for one specific video, in pixel coordinates on its first frame. For a new video, copy a config file and update `belt.roi`, `belt.direction`, `counting.line` and `counting.direction`. Then run it with `--config <your file>`.

## 7. Input and Output Data

The models, datasets and sample data are in this Google Drive folder:

**Google Drive:** https://drive.google.com/drive/folders/1JSsK4qT75V7_dg1kN3Ca9dFkgX25IGbt?usp=sharing

The folder contains:

- The trained models and model weights it needs.
- Input datasets.
- Sample input data for testing.
- Sample output data generated by the project.

**Where these resources go**

| Resource | Put it in | Used by |
|---|---|---|
| Model weights | `models/` (file names from section 5, step 5) | `detection.model_path` and `detection.base_model` in the config |
| Input videos | `data/` (create this folder) | `video.source` in the config, or `--source` on the command line |
| Sample outputs | Anywhere (for reference) | Compare them with what the project writes to `outputs/` |

**How to test with the sample input**

1. Download a sample video from the Google Drive folder into `data/`.
2. If it is the demo video `5903898-hd_1920_1080_30fps.mp4`, run:
   ```bash
   python main.py --config config/config_5903898.yaml
   ```
3. For any other video, run it with `--source data/<video file>` and a config file whose belt area and counting line match that video (see "Using your own video" above).
4. Compare the results in `outputs/` with the sample output data from the Google Drive folder.

## 8. Expected Output

**On screen and in the log**

The program logs progress while it runs, then prints a summary. Example from a run on the demo video with a CUDA GPU:

```
Frames processed : 607 (20.22 s of video) in 13.9 s -> 43.7 FPS
Objects counted  : 9 {'parcel': 9} (reverse crossings ignored: 0)
Tracks created   : 18
Belt speed       : mean 201.744, min 82.330, max 297.668 px/s | stop events: 0
Calibration      : PIXEL MODE (uncalibrated, px/s)
```

**Saved files** (`<video>` is the input file name without its extension):

| Output | Location |
|---|---|
| Annotated video | `outputs/annotated_videos/<video>_annotated.mp4` |
| Per-frame metrics (count, belt speed, status, object speed, camera offset, timings) | `outputs/metrics/<video>_annotated_metrics.csv` |
| Run summary (totals, when each object was counted, belt speed stats, stop events) | `outputs/metrics/<video>_annotated_summary.json` |
| Log file | `outputs/logs/conveyor_monitor.log` |

**The annotated video shows:**

- A box around each object, with its ID, confidence and speed. The box turns green and shows `COUNTED` once the object is counted.
- The counting line. It flashes green when an object is counted.
- The belt area outline, and small arrows showing the measured belt motion.
- A status panel with the total count, the belt speed and status, the FPS and the calibration mode.
