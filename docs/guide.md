# Remove Jitter GNM Mesh · Guide

[Back to the README](../README.md)

Download [`Remove_Jitter_GNM.py`](../Remove_Jitter_GNM.py) and try it on your own capture.

**Compatibility:** Use your own GNM Head v3, Head v4 or OpenXR Head v4 animation. Just keep the original 17,821 vertices in their original order. The cartoon in the video uses a custom setup, not the standalone script.

<details>
<summary>Installation & usage</summary>

For animated mesh exports, use Python 3.10+ with NumPy and SciPy:

```sh
python -m pip install numpy scipy
python Remove_Jitter_GNM.py take.npz
```

The script saves `take_stabilized.npz` next to your original. It also accepts a NumPy `.npy` sequence or a folder of OBJ frames. Supply `--fps` if the frame rate isn't stored and isn't 30. Run `python Remove_Jitter_GNM.py --help` for options.

</details>

## Using v1.1

By default, v1.1 reads tracking data from a compatible input NPZ, or you can supply a separate NPZ alongside a raw mesh. The script does **not** estimate confidence from mesh size, depth or video resolution. If you have no tracking data, it runs the original filter.

```sh
# Same raw mesh, two separate outputs
python Remove_Jitter_GNM.py raw.npy --fps 30 --tracking tracking.npz -o v1.1.npy
python Remove_Jitter_GNM.py raw.npy --fps 30 --mode classic -o v1.0.npy
```

<details>
<summary>Tracking format and Python API</summary>

Use one face, the same frame order and the same image coordinates throughout. T is the number of animated frames, excluding a prepended neutral mesh.

| NPZ key | Shape | Meaning |
| --- | --- | --- |
| `landmarks` or `xy` | (T, 729, 2) | Full-face landmark positions in pixels |
| `sigma` | (T, 729) or (T, 729, 1) | Per-landmark uncertainty in the same pixels, not normalized fitting weights |
| `landmark_indices` | (729,) | Zero-based GNM vertex IDs in landmark order, including the 72 lip points |
| `fps` (optional) | scalar | Frame rate in frames per second |

The script uses `--fps` or the mesh frame rate, then the tracking rate if neither was supplied, otherwise 30 fps. A separate track must match the selected rate. A mismatch stops the script before it writes any output. Changing `--fps` corrects metadata; it does not resample frames.

Not all GNM exports contain these fields. Supply the matching indices from your tracker, not the position of each point in the list. The script cannot verify that an external track belongs to the right person. A missing field in the input selects the v1.0 filter; explicitly supplying an incomplete tracking file is an error.

```python
import numpy as np
from Remove_Jitter_GNM import stabilize

raw = np.load("raw.npy", allow_pickle=False)
with np.load("tracking.npz", allow_pickle=False) as track:
    clean = stabilize(raw, fps=30, tracking=track)
```

For each region, v1.1 divides median landmark uncertainty by the face width. When measuring width, it ignores an outermost point if the gap to its neighbor exceeds 10% of the span between the second leftmost and second rightmost points.

The onset is 0.85% for each eye area, 0.9% for the nose, 1% for the mouth, 1.1% for the forehead and brows, 1.25% for the cheeks and 1.4% for the chin. These are fixed heuristics, not learned thresholds. The blend ramps up over the next 0.7 percentage points, with a 36 ms transition filter. Regions with fewer than four core landmarks stay on the original filter.

The stronger branch uses a 90 ms Gaussian weighted toward more reliable frames. Eye regions reduce or suspend the extra smoothing around blinks and quick changes in gaze. Soft masks blend the regions at their boundaries. Both branches read the **raw** motion in head space, not each other's output. Filter once, at the capture frame rate.

</details>

## Demos and measurements

### The Usual Suspects · five faces in one shot

We tracked five faces in the lineup from *The Usual Suspects*. Watch **P5, the pink mesh on the far right**, as he lifts his head.

![The five tracked faces, from blue P1 on the left to pink P5 on the right.](five-faces.gif)

**P5 up close.** In the first second, v1.0 reduced full-face jitter by **48.8%** and v1.1 by **66.4%** compared with the unfiltered mesh. Watch the lip corners and chin.

![Pink mesh at one-third speed. Full-face jitter vs. raw: 0%, −48.8% with v1.0, −66.4% with v1.1.](lineup.gif)

**Raw (no filter) → v1.0 → v1.1** · Both close-ups show the mouth to make small movements easier to see. The percentages measure jitter across the **whole face** over each excerpt, with head motion removed.

### Fast French speech

In the fast French speech excerpt, tracking stayed reliable. The two versions were nearly tied: **58.4%** less jitter with v1.0 and **58.5%** with v1.1. Across the full six-second test at 40% resolution, all 11 mouth-opening peaks and 11 minima stayed on the same frames as v1.0.

![French speech at half speed. Full-face jitter vs. raw: 0%, −58.4% with v1.0, −58.5% with v1.1.](french-speech.gif)

[Wikitongues / Maxime Rioux](https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Maxime_speaking_Qu%C3%A9becois_French.webm) · Facial motion extracted, rendered as three meshes and slowed down. This speech GIF is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Original demo

The original 10-second benchmark uses 4,281 facial vertices in head space and takes the median over all vertex/frame pairs, excluding the neutral pose and endpoints. The measured reduction was 83.4% in both versions.  All 300 frames matched v1.0 exactly, vertex for vertex. Strong smoothing can still merge small movements when tracking is poor.

🎯 **98% of vertex adjustments were under 0.33 mm (0.013 inches)**, and subtle details like the brow raise and both quick blinks still peaked on **the exact same frames**.<br>
### Timing setup

The README reports wall-clock time from launching Python to process exit, using the full clips, one face per run. For each clip, we ran v1.1 in a fresh Python process five times on an AMD Ryzen 9 9950X and report the median. The script read and wrote uncompressed `.npy` meshes and loaded the matching tracking data via `--tracking`. The original demo used head-local vertices with a neutral first frame; the two other tests included head motion. These timings exclude generating the meshes and rendering the videos.

<details>
<summary>How we measured it, and what the numbers don't show</summary>

For the two close-ups, we used the same settings throughout. After removing rigid head motion, we measured each vertex's 3D distance from the midpoint of its two neighboring frames. We took the median over 4,592 facial surface vertices (GNM's hockey mask), then the median over time. This measures abrupt changes, including some real motion, not ground-truth tracking error.

**Close-ups vs. raw:** We aligned each sequence independently to remove head motion. The pink excerpt uses frames 0–23 and the speech excerpt uses frames 25–76 (zero-based), giving 22 and 50 interior frames respectively. We compute the percentage change as `100 × (filtered jitter / raw jitter − 1)` before rounding to one decimal place. Zero is the unfiltered baseline, not an absence of jitter. Playback speed does not affect the measurements.

**Additional tests vs. v1.0:** Over the full five seconds, v1.1 reduced measured jitter by 17% on the purple face and 0.1% on the pink face compared with v1.0. The largest gains were at the start.

The lineup clips each have 120 frames at 23.976 fps. The opening windows use the first 23 (purple) and 11 (pink) interior frames; the full clips use all 118 interior frames. Results below are relative to v1.0, not the raw mesh.

| Opening window | Full face | Forehead | Brows | Around the eyes | Nose | Cheeks | Chin | Lips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Purple · 1 s | −54% | −28% | −30% | −33% | −39% | −57% | −84% | −85% |
| Pink · 0.5 s | −51% | −25% | −40% | +0.4% | −56% | −60% | −81% | −87% |

The regional measurements use anatomical vertex groups, not the filter's overlapping masks. Not every region improves in every window. On the pink face, jitter around the eyes rose slightly in the opening and fell by 1.8% over the full clip. The first mouth opening was smaller. On the purple face, two small early mouth movements merged, and the minimum between the two largest openings moved from frame 40 to 45 (zero-based). Both opening peaks stayed on frames 33 and 68.

The speech test used 01:40–01:46 at 30 fps, first at 1280 × 720 and then at 512 × 288. We measured the distance between vertices 4579 and 4578, counting peaks and minima with at least 2 mm prominence and 3 frames of separation. This tests restraint, not whether strong smoothing preserves every syllable. [Source license: CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

</details>
