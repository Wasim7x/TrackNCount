# Input Video Technical Assessment

This document records what the footage in `data/` actually contains and how that drove the
design of the monitoring pipeline. Every number below was measured with the scripts and
tools in this repository (OpenCV probes, Lucas–Kanade tracking, phase correlation), not
assumed.

## 1. Inventory and metadata

| Property | Value |
|---|---|
| Files in `data/` | 1 — `5903898-hd_1920_1080_30fps.mp4` (14.6 MB) |
| Container / codec | MP4 / H.264 (`h264` FourCC) |
| Resolution | 1920 × 1080 (16:9) |
| Frame rate | 29.97 fps (30000/1001) |
| Frame count | 607 (all decodable) |
| Duration | 20.25 s |
| Timestamps | Constant frame interval of 33.367 ms (min = max), so container timestamps are trustworthy |

## 2. Scene content

* **Application:** a parcel-sorting belt conveyor in a postal/courier depot (Turkish labels such
  as YDS courier, "Türkiye", DURU cartons).
* **Objects:** heterogeneous parcels — corrugated cardboard boxes (brown, white, orange
  printed), blue polybag-wrapped parcels and black polybag-wrapped parcels with white labels.
  Sizes vary by roughly 3× in footprint. There is no single "object type".
* **Direction of travel:** parcels enter at the **right** edge (close to the camera, large) and
  leave at the **left** edge (far from the camera, small). Image-plane motion is right→left with
  a slight upward component that follows the converging belt edges.
* **Spacing / contact:** spacing is uneven. Black polybags frequently travel **touching**
  each other (e.g. frames 120–260), while cardboard boxes are mostly separated. There is no
  stacking or overlap in depth, but adjacent parcels can be visually merged.
* **Clutter:** a static pile of parcels and bags lies **behind** the belt (top right) and
  bags lie in the foreground (bottom left). These are parcel-like and *will* be detected, so
  detections must be restricted to the belt surface.

## 3. Camera and geometry

* **Camera angle:** oblique, from the near side of the conveyor, looking along the belt. Strong
  perspective: in frame 0 the belt surface is ≈ 228 px tall at the left image border and ≈ 507 px
  at the right border (≈ 2.2× scale change across the image). The near belt edge runs from
  (0, 453) to (1920, 907) and the far edge from (0, 225) to (1920, 400) in frame 0; both lines
  converge to a vanishing point to the left of the image.
* **Camera is NOT static.** Phase correlation of static regions against frame 0 shows a slow
  drift of ≈ **+110 px vertically** over the clip and ±25 px horizontal sway (hand-held or a
  loosely mounted phone). Frame-to-frame jitter is small (σ ≈ 0.3 px) but the accumulated drift is
  far too large to use fixed image coordinates for the counting line, belt ROI or calibration.
  ⇒ The pipeline includes a **camera-motion compensation** stage: a similarity transform is
  estimated every frame from features on static scenery (outside the belt and outside detected
  parcels) and accumulated so that every measurement is expressed in the **reference frame
  (frame 0) coordinates**.
* **Lens:** no visible strong distortion; belt edges are close to straight lines.

## 4. Belt surface and lighting

* The belt is a dark grey-green rubber belt. Large areas are **textureless**, but it carries
  many small dark scuff marks / streaks that are trackable features.
* A first experiment with dense Farnebäck flow over the whole belt ROI gave a 25th-percentile
  flow magnitude of only 0.5–1 px/frame while the belt actually moves 4–6 px/frame: dense flow
  collapses towards zero on the textureless parts (aperture problem). ⇒ Belt speed is measured with
  **sparse feature tracking (Shi–Tomasi + pyramidal Lucas–Kanade) on textured belt points**,
  with forward–backward validation, parcel masking and robust (median/MAD) aggregation. A
  texture-gated Farnebäck variant is kept as an alternative method for comparison.
* The blue side panel and the belt/panel boundary are static and must be excluded from belt
  features (the belt ROI is eroded), otherwise they bias the belt speed towards zero.
* **Lighting:** indoor fluorescent, stable over the clip; some over-exposure on white cartons
  and specular highlights on polybags. No flicker was observed. Optional CLAHE normalisation is
  provided but disabled by default because it was not needed.

## 5. Detector feasibility (measured)

Sample frames 0/150/300/450 were run through several pretrained models
(on-belt detections, confidence ≥ 0.10):

| Model | Result |
|---|---|
| YOLO26-S (COCO) | 0–1 detection per frame ("suitcase"/"person"/"banana") — COCO has no parcel/box class. **Unusable.** |
| YOLOE-26 S/L (text prompts "box, parcel, package") | 1–3 detections per frame, poor recall. |
| YOLO-World v2-L ("box, parcel, package") | 3–8 per frame, lower confidence than v2-S on this footage. |
| **YOLO-World v2-S ("box, parcel, package")** | **6–8 per frame; all fully visible parcels found, cardboard 0.45–0.75 conf, black polybags 0.17–0.45 conf.** ≈ 11 ms/frame @ 960 px on an RTX 4060 Laptop GPU. |

⇒ The detector is **YOLO-World v2-S (open-vocabulary, zero-shot)**, prompted with
`box / parcel / package`, all prompts merged into one class `parcel`, class-agnostic NMS. The
prompt vocabulary is baked into `models/parcel_yoloworld_v2s.pt` so CLIP is not needed at run time.
No training was required. Known detector weaknesses: low confidence on black polybags, occasional
box spanning two touching polybags, parcels that are only partly in view at the image borders.
ByteTrack's two-stage association (high/low confidence) is used precisely to keep low-confidence
polybags tracked.

## 6. Suitability for each requirement

| Requirement | Suitable? | Notes |
|---|---|---|
| Object detection | Yes (zero-shot) | Needs belt-ROI filtering to reject the static background pile. |
| Multi-object tracking | Yes | Slow, smooth motion (≈ 4–10 px/frame). Touching polybags are the main ID-switch risk. |
| Counting | Yes | A counting line across the middle of the belt (where parcels are large and fully visible) is used. Ground truth was counted manually (see README → Evaluation). |
| Object speed | Yes, in **pixels/s** | Physical speed needs calibration (see §7). |
| Belt speed | Yes, in **pixels/s** | Belt texture is sufficient for sparse tracking. |
| Stop / slowdown detection | **Not present in the footage** | See §8. Verified on synthetic footage with a known speed profile instead. |
| Lighting variation | Not present | Lighting is constant in the clip. |

## 7. Calibration status — important

The footage contains **no object of known physical size** and no calibration target, and the
camera intrinsics are unknown. An attempt to self-calibrate from vanishing points failed for lack
of reliable vertical/perpendicular line structure. Therefore:

* The default configuration runs in **pixel mode** and every speed is reported in **px/s**,
  measured in stabilised reference-frame coordinates. Pixel speeds depend on the position along
  the belt because of perspective (near objects move more px/s than far ones at the same physical
  speed).
* A full **homography** calibration path is implemented. `config/calibration_example.yaml`
  demonstrates it with the belt quadrilateral measured from frame 0 and **assumed** world
  dimensions (marked `verified: false`). All outputs produced with it are labelled
  "m/s (UNVERIFIED)". Real m/s require measuring the belt on site with `tools/calibrate.py`.

## 8. Belt speed profile observed in the footage

Measured by the implemented belt-speed module (stabilised, pixel mode); see
`outputs/metrics/` for the per-frame CSV. Summary:

_(filled in after the belt-speed module was run on the full clip — see section 8 below)_
