# Real-Time Conveyor Belt Counter

A computer vision system that watches a conveyor belt through a single fixed camera and reports, live:

1. How many objects have passed
2. The speed of each object (cm/s)
3. The speed of the belt itself (cm/s)

It uses classical computer vision (OpenCV, NumPy, SciPy), runs on a CPU and needs no model weights or training data. That keeps it light enough for edge devices.

Built for the Guardex AI Computer Vision & AI assignment (Task 1).

## Demo

<!-- DEMO VIDEO: replace this line with the video, see "Adding the demo video" in the instructions you were given -->

## Features

- **Camera-angle correction.** Four clicked corners define a top-down view in real units (cm), so an off-angle CCTV view still gives true distances and speeds.
- **Lighting tolerance.** The belt colour is re-estimated every frame, so gradual or sudden light changes do not break detection, and a stopped object never fades into the background.
- **Touching objects.** Objects that touch are separated at their narrow "neck". Objects that touch after being seen separately keep their own identity.
- **Belt speed independent of objects.** Measured from optical flow on the bare belt texture, so a slow-down or full stop shows up even with no objects present.
- **Counts each object once.** A tracker follows every object and counts it when it crosses a virtual line.
- **Honest speed labels.** If an object cannot be measured cleanly (for example while merged with a neighbour), its speed is taken from the belt and shown with `~`. The CSV records this as `belt_estimate`.

## How it works

| Step | What happens | Why |
| :--- | :--- | :--- |
| 1. Rectify | A homography maps the clicked belt rectangle to a top-down view (8 px per cm). | Pixel movement becomes real distance, whatever the camera angle. |
| 2. Segment | Pixels whose colour differs from the belt colour in that row are foreground. | No training needed, and it adapts to lighting. |
| 3. Separate | Merged blobs are split by remembered outlines, or by eroding at the neck. | Touching objects must not be counted as one. |
| 4. Track | Objects are matched frame to frame using positions predicted from the belt speed. | Each object keeps one identity and is counted once. |
| 5. Measure | Object speed comes from a line fitted to its recent positions. Belt speed comes from optical flow on bare belt. | Both speeds are measured, so they can disagree, for example for a slipping object. |
| 6. Count | An object is counted when it first crosses the count line (65% along the belt by default). | One count per object, even if it stops near the line. |

## Installation

Requires Python 3.9 or newer.

```bash
git clone https://github.com/mani787060/conveyor-belt-counter.git
cd conveyor-belt-counter
pip install -r requirements.txt
```

## Usage

**1. First run, with calibration.**
Give the real size of the belt rectangle you will click:

```bash
python conveyor_counter.py --source myvideo.mp4 --length-cm 80 --width-cm 30
```

A window opens. Click four corners of that rectangle on the belt, in this order (by direction of travel):

1. upstream, far side
2. downstream, far side
3. downstream, near side
4. upstream, near side

Press `Enter` to save. The calibration is stored in `calib.json`. Press `q` at any time to stop.

**2. Later runs reuse the saved calibration:**

```bash
python conveyor_counter.py --source myvideo.mp4
```

**3. Live camera or stream:**

```bash
python conveyor_counter.py --source 0            # webcam
python conveyor_counter.py --source <stream URL> # network camera
```

## Options

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--source` | `0` | Video file, camera index or stream URL |
| `--config` | `calib.json` | Where the calibration is stored |
| `--recalibrate` | off | Click the corners again (use after moving the camera) |
| `--length-cm`, `--width-cm` | none | Real size of the clicked rectangle (first run only) |
| `--thresh` | `22` | Colour difference from the belt. Lower finds fainter objects, higher ignores noise |
| `--min-area-cm2` | `6` | Smallest object to track |
| `--line` | `0.65` | Count line position, as a fraction of belt length |
| `--out` | `output.mp4` | Annotated output video |
| `--csv` | `objects.csv` | Per-object log |
| `--no-show` | off | Run without opening windows |

## Output

- **On screen / `output.mp4`:** running count, belt speed, processing FPS, and each object's outline and speed.
- **`objects.csv`:** one row per counted object: `object_id`, `time_s`, `speed_cm_s`, `belt_speed_cm_s`, `speed_source`.

## Project structure

```text
conveyor-belt-counter/
├── conveyor_counter.py   # the real-time system
├── simulate.py           # builds a synthetic test video with known ground truth
├── evaluate.py           # compares the CSV with that ground truth
├── requirements.txt
├── .gitignore
└── README.md
```

## Testing on a synthetic belt

`simulate.py` draws an off-angle belt with a slow-down, a full stop, lighting jumps and touching objects, and prints the true count.

```bash
python simulate.py
python conveyor_counter.py --source sim.mp4 --config sim_calib.json --no-show
python evaluate.py
```

Results on this 30-second simulated video (12 objects, 640x480, 2-core CPU):

| Case | Objects counted | Object-speed error | Belt-speed error | Speed |
| :--- | :--- | :--- | :--- | :--- |
| Default | 12 of 12 | 0.03 cm/s mean | 0.00 cm/s | about 33 FPS |
| Two boxes placed exactly face to face (`python simulate.py --flush`) | 11 of 12 | 0.01 cm/s mean | 0.00 cm/s | about 35 FPS |

This is a synthetic test and not a claim about real-world accuracy. Results on real footage depend on the camera, lighting and belt.

<!-- REAL RESULTS: after filming your own belt, add your own measured results here -->

## Assumptions

- Fixed camera, and objects and belt travel in one direction along the clicked rectangle.
- The belt is a fairly uniform colour with small irregular marks, which are used to measure belt speed.
- Objects differ in colour from the belt and are larger than about 3 x 3 cm.

## Known limitations

- **Flush objects.** Boxes already pressed face to face when they enter the view look like a single object.
- **Tall objects.** Speed is measured on the belt plane, so an object's top reads fast by about height / (camera height - height).
- **Plain belts.** With no visible texture, belt speed cannot be measured.
- **Similar colours and strong shadows.** Objects coloured like the belt, or hard shadows, can break segmentation.

## Ideas for improvement

- A small trained segmentation model for hard colour and shadow cases.
- Count by object type or size.
- Automatic alerts when the belt slows or stops.
- Automatic calibration from a printed marker on the belt.

## Demo video of the project


https://github.com/user-attachments/assets/794a3bd3-214d-413d-9afe-d40ff05bc827

