# AI Exam Proctoring System

**Real-time online-exam monitoring with computer vision — identity verification, gaze and head-pose tracking, object detection and a supervisor dashboard.**

[Project page](https://meligy45002.github.io/AI-Exam-Proctoring-System-with-InsightFace-MediaPipe-YOLOv8/) · [Requirements](requirements.txt)

A real-time AI system that monitors online exams using three complementary computer-vision models and logs every violation as reviewable evidence:

- **Identity verification** — InsightFace (`buffalo_s`) face embeddings, with an OpenCV Haar Cascade fallback if InsightFace cannot be installed
- **Gaze & head pose** — MediaPipe Face Mesh (468 landmarks) for head yaw / pitch; OpenCV eye-detection fallback
- **Object detection** — YOLOv8n (COCO classes: person, cell phone, laptop), with MobileNet-SSD fallback
- **Live supervisor dashboard** — Streamlit UI with live webcam monitoring, alerts, student registration, session reports and CSV export
- **Lightweight CLI** — `proctor_cli.py` for headless proctoring or recording output video

> **Team project (5 members).** Roles: Ahmed Mohamed Ezzat (Project Lead, Face Recognition), Ahmed Mousa Mousa (Gaze Tracking & MediaPipe), Ahmed Ahmed Salah (Object Detection & YOLO), Ahmed Ehab Kandeel (Streamlit Dashboard & UI), Ahmed Mohamed El Sayed (Data Pipeline & Reporting).

---

## Architecture

```mermaid
flowchart LR
    CAM["Webcam frame"] --> FD["Face detection & identity<br/>InsightFace · Haar fallback"]
    CAM --> GZ["Gaze & head pose<br/>MediaPipe Face Mesh"]
    CAM --> OD["Object detection<br/>YOLOv8n · MobileNet-SSD fallback"]
    FD --> AN["Violation Analyzer<br/>sensitivity, cooldown, severity"]
    GZ --> AN
    OD --> AN
    AN --> UI["Streamlit dashboard<br/>live alerts · tabs"]
    AN --> LOG["Evidence logs<br/>JSON + CSV · screenshots"]
    UI --> LOG
```

## Violation types

| Violation | Severity | Trigger |
| --- | --- | --- |
| Multiple persons detected | CRITICAL | More than one face / person in frame |
| Phone detected | CRITICAL | Mobile phone in frame |
| Identity mismatch | CRITICAL | Unregistered or different person |
| Student not visible | HIGH | No face in frame |
| Looking away (left / right) | HIGH | Head yaw beyond ±20° |
| Laptop detected | HIGH | Laptop in frame |
| Looking away (up / down) | MEDIUM | Head pitch beyond ±15° |

Alerts are debounced by a configurable **sensitivity** (consecutive frames, default 7) and a per-type **cooldown** (default 5 s). Thresholds live in the Streamlit sidebar or CLI flags.

## Tech stack

`Python` · `OpenCV` · `InsightFace` · `onnxruntime` · `MediaPipe` · `Ultralytics YOLOv8` · `Streamlit` · `Pandas` · `Matplotlib` · `Pillow`

## Project structure

```text
app.py                  Streamlit dashboard (live proctoring, registration, report, settings)
proctoring_engine.py    Core engine: FaceDetector, GazeTracker, ObjectDetector, ViolationAnalyzer
proctor_cli.py          Headless CLI proctoring and optional MP4 recording
register_student.py     Student face registration from webcam or uploaded photo
noise_test.py / noise_test_page.py   Audio/noise prototypes
requirements.txt        Python dependencies
```

## Getting started

**Requirements:** Python 3.10+, a webcam, and a C++ compiler if installing InsightFace on Windows.

```bash
git clone https://github.com/Meligy45002/AI-Exam-Proctoring-System-with-InsightFace-MediaPipe-YOLOv8.git
cd AI-Exam-Proctoring-System-with-InsightFace-MediaPipe-YOLOv8
python -m venv venv
# Windows: venv\Scripts\activate   |   macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
mkdir -p data/registered_faces data/screenshots
```

Models download automatically on first run: InsightFace `buffalo_s` (~30 MB) and `yolov8n.pt` (~6 MB, saved under `models/`).

### Register students

```bash
python register_student.py --name "Ahmed Mohamed" --id "20210001"
python register_student.py --name "Sara Khaled" --id "20210002" --upload photo.jpg
```

### Run the dashboard (recommended)

```bash
streamlit run app.py     # http://localhost:8501
```

| Tab | Purpose |
| --- | --- |
| Live Proctoring | Real-time webcam monitoring with live alerts |
| Student Registration | Register faces via webcam or upload |
| Exam Report | Violation history, charts and CSV export |
| Settings | Thresholds, sensitivity, alert options |

### Run the CLI

```bash
python proctor_cli.py --student "Ahmed Mohamed"
python proctor_cli.py --sensitivity 8 --no-phone --output recording.mp4 --show-fps
```

## Outputs

- `data/violation_log.json` — structured violation records (time, type, severity, student, confidence)
- **Exam Report → Download Report (CSV)** — time, violation type, severity, student name, confidence score
- `data/screenshots/` — evidence snapshots for flagged frames
- `data/registered_faces/<Name_ID>/` — enrolled student face images

## Limitations

- I am reporting this as a prototype: there is **no labelled evaluation set or accuracy benchmark** in the repository yet. Thresholds (yaw/pitch, sensitivity, recognition confidence) are defaults and need calibration per room, camera and lighting.
- Looking-away and object detection are frame-based and can be confused by lighting, occlusions, glasses or background posters; a human supervisor should review alerts before acting on them.
- The Streamlit app and the engine have not been packaged with automated tests yet.
- Audio/noise prototypes (`noise_test.py`) are exploratory and not part of the core Streamlit flow.

## Ethics & privacy

This kind of system processes **biometric data (face embeddings) and exam video**, so it should only be used with informed consent, a lawful basis, clear retention rules and human oversight. The repository's `.gitignore` keeps registered faces, screenshots and logs out of version control — treat them as sensitive personal data. Automated flags are **signals for a human reviewer, not proof of misconduct**, and should never be the sole basis for academic penalties.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| InsightFace install fails (Windows) | `pip install insightface --no-build-isolation`, or use conda-forge; the engine falls back to Haar cascades |
| MediaPipe issues | `pip install mediapipe --upgrade` |
| Low FPS | Lower camera resolution to 640×480, disable phone detection (`--no-phone`); object detection already runs every 3rd frame |
| Camera not detected | `python -c "import cv2; print(cv2.VideoCapture(0).isOpened())"` |

## License

[MIT](LICENSE)
