# dlib-face-unlock

A standalone, from-scratch facial recognition engine built with **OpenCV** and **Dlib** — no cloud APIs, no paid SDKs. It opens your webcam, detects your face, maps all 68 facial landmarks, computes a 128-dimensional face embedding, and uses it to enroll and unlock (recognize) faces locally.

## Features

- Camera auto-detection with a selection menu when multiple cameras are connected
- Live high-resolution preview with manual capture (SPACE to snap, ESC to cancel)
- Face detection with bounding box (Step 1)
- 68-point facial landmark mapping with visible contours — jawline, eyebrows, nose, eyes, lips (Step 2)
- 128-d ResNet face embedding generation (Step 3)
- Face matching via Euclidean distance (`compare_faces`)
- Simple **Enroll → Scan → Unlock** workflow with a local JSON face database
- Auto-downloads the required dlib model files on first run

## How it works

1. **Enroll** — capture a photo, extract its 128-d embedding, and save it under a name in `known_faces.json`.
2. **Scan to unlock** — capture a new photo, compute its embedding, and compare it against every enrolled face. If the Euclidean distance to the closest match is below the threshold (default `0.6`), it's a match.

## Requirements

- Python 3.10 – 3.12 (dlib has no prebuilt wheels for very new Python versions — 3.12 is recommended)
- A working webcam

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/dlib-face-unlock.git
cd dlib-face-unlock

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note:** `dlib-bin` provides prebuilt Windows/Linux/macOS wheels for supported Python versions, so you don't need CMake or a C++ compiler. If it's unavailable for your Python version, install CMake + a C++ build toolchain and use `dlib` instead.

The two dlib model files (`shape_predictor_68_face_landmarks.dat` and `dlib_face_recognition_resnet_model_v1.dat`) are downloaded and extracted automatically the first time you run the script — no manual download needed.

## Usage

```bash
python face_recognizer.py
```

You'll be asked to pick a camera (if more than one is connected), then presented with a menu:

```
1) Enroll a new face
2) Scan face to unlock
3) Exit
```

- **Enroll a new face** — type a name, frame your face in the preview window, press SPACE to capture. Your embedding is saved to `known_faces.json`.
- **Scan face to unlock** — capture a live photo; it's compared against everyone enrolled. You'll see `[MATCH FOUND] ... >>> UNLOCKED <<<` or `[NO MATCH] ... >>> ACCESS DENIED <<<`.

You can also run it against a static image instead of the webcam:

```bash
python face_recognizer.py path/to/photo.jpg
```

## Project structure

```
face_recognizer.py     # Main engine: detection, landmarks, embeddings, enroll/unlock workflow
requirements.txt        # Python dependencies
.gitignore              # Excludes venv, downloaded models, and generated runtime data
```

Generated at runtime (git-ignored, not committed):
- `shape_predictor_68_face_landmarks.dat`, `dlib_face_recognition_resnet_model_v1.dat` — downloaded models
- `known_faces.json` — your local enrolled-face database
- `target.jpg`, `scan_attempt.jpg`, `enroll_*.jpg` — captured photos

## API reference

```python
compare_faces(vector1, vector2, threshold=0.6)
```
Returns `(is_match: bool, distance: float)` — the Euclidean distance between two 128-d embeddings. Lower distance means a closer match; `0.6` is the commonly used dlib threshold.

## Roadmap / ideas for contributors

- Multi-face enrollment per person (average multiple embeddings for robustness)
- Liveness detection to prevent photo spoofing
- REST API wrapper for remote unlock requests
- GUI camera picker instead of terminal menu

## Author

Built by **[Ashwani Tiwari](https://ashwanitiwari.com/)**.

## Contributing

Issues and PRs are welcome. This project is intentionally kept dependency-light and dependency-transparent (pure OpenCV + Dlib, no black-box cloud face APIs).
