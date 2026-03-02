# 🎓 AI-Based Exam Proctoring System

[![CI](https://github.com/yourusername/exam-proctoring/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/exam-proctoring/actions)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)](https://opencv.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A real-time, AI-powered exam proctoring system that detects cheating behaviors using computer vision — running entirely locally with no cloud dependency.

---

## 🔍 Detection Modules

| Module | Method | Detects |
|--------|--------|---------|
| 👁️ **Eye Tracking** | LBP landmarks + EAR | Looking away, eyes closed, gaze deviation |
| 🧑 **Face Detection** | DNN SSD + Haar | No face, face absence, occlusion |
| 🧭 **Head Pose** | PnP solver + Euler angles | Looking left/right/up/down |
| 👥 **Multi-Person** | HOG + YOLO + face count | Extra persons assisting student |

### Detection Flow

```
Camera Frame
     │
     ├─► Face Detector ──────► No face alert
     │         │
     │         ▼
     ├─► Eye Tracker ────────► Gaze deviation alert
     │         │
     │         ▼
     ├─► Head Pose ──────────► Off-axis gaze alert
     │         │
     │         ▼
     └─► Multi-Person ────────► Extra person alert
               │
               ▼
         Alert Manager ──────► Risk Score + Report
```

---

## 🚀 Quick Start

### Install

```bash
git clone https://github.com/yourusername/exam-proctoring.git
cd exam-proctoring
pip install -r requirements.txt
```

### Download Models (Recommended)

```bash
python download_models.py
```

This downloads (all optional but improve accuracy):
- `shape_predictor_68_face_landmarks.dat` — dlib landmarks (blink + precise head pose)
- `res10_300x300_ssd_iter_140000.caffemodel` — OpenCV DNN face detector
- `yolov3-tiny.weights` — YOLOv3 person detector

### Run

```bash
# Basic
python main.py --student-id STU001 --exam-id MATH101

# With sensitivity and time limit
python main.py --student-id STU001 --exam-id MATH101 \
               --sensitivity high --duration 90

# Save session video
python main.py --student-id STU001 --exam-id MATH101 \
               --save-video session.mp4

# Headless (server mode)
python main.py --student-id STU001 --exam-id MATH101 \
               --no-display --save-video output.mp4
```

---

## 📁 Project Structure

```
exam-proctoring/
├── main.py                    # Entry point — main detection loop
├── config.py                  # All tunable parameters
├── download_models.py         # Model download helper
├── requirements.txt
│
├── utils/
│   ├── eye_tracker.py         # Eye gaze + blink detection
│   ├── face_detector.py       # DNN/Haar face detection
│   ├── head_pose.py           # PnP head orientation estimator
│   ├── multi_person.py        # HOG + YOLO person detector
│   ├── alert_manager.py       # Alert deduplication + escalation
│   ├── report_generator.py    # JSON + HTML report generation
│   └── logger.py
│
├── models/                    # Downloaded model files
│   ├── shape_predictor_68_face_landmarks.dat   (download)
│   ├── deploy.prototxt                          (download)
│   ├── res10_300x300_ssd_iter_140000.caffemodel (download)
│   └── yolov3-tiny.weights                      (download)
│
├── tests/
│   └── test_system.py
│
├── reports/                   # Auto-generated per session
│   ├── report_EXAM001_STU001_20240101_120000.html
│   └── report_EXAM001_STU001_20240101_120000.json
│
└── logs/
    └── proctor.log
```

---

## ⚙️ Configuration

Edit `config.py` to tune all thresholds:

```python
HEAD_POSE = {
    "yaw_degrees":   25,   # Left/right (lower = stricter)
    "pitch_degrees": 20,   # Up/down
    "roll_degrees":  30,   # Tilt
    "consec_frames": 10,   # Frames before alert
}

EYE = {
    "ear_threshold": 0.22,  # Below = eyes closed
    "closed_max_frames": 15,
}
```

### Sensitivity Presets

| Level | Yaw | Pitch | Away Frames | Use Case |
|-------|-----|-------|-------------|----------|
| `low` | ±40° | ±35° | 45 frames | Relaxed monitoring |
| `medium` | ±25° | ±20° | 30 frames | Standard exams |
| `high` | ±15° | ±12° | 15 frames | High-stakes exams |

---

## 📊 Reports

After each session, two files are auto-generated in `reports/`:

**HTML Report** — opens in any browser:
- Verdict: CLEAR / SUSPECT / HIGH RISK
- Risk score (0–100)
- Violation breakdown by type
- Full timestamped violation log

**JSON Report** — for integration:
```json
{
  "student_id": "STU001",
  "exam_id": "MATH101",
  "stats": {
    "risk_score": 23.5,
    "verdict": "SUSPECT",
    "total_violations": 12,
    "by_type": {"HEAD_POSE": 8, "EYE_MOVEMENT": 4}
  },
  "violations": [...]
}
```

---

## 🎮 Controls

| Key | Action |
|-----|--------|
| `Q` | End session and generate report |

---

## 🚨 Alert Types

| Alert | Severity | Trigger |
|-------|----------|---------|
| `NO_FACE` | HIGH | Face absent for 30+ frames |
| `EYE_MOVEMENT` | MEDIUM/HIGH | Gaze off-center 15+ frames |
| `HEAD_POSE` | MEDIUM/HIGH | Head angle exceeds threshold |
| `MULTI_PERSON` | HIGH | 2+ persons detected |

Alerts escalate from MEDIUM → HIGH after 5+ repeated violations.

---

## 🧪 Tests

```bash
pytest tests/test_system.py -v
```

---

## 🔧 Extending

### Add Phone Detection

```python
# In utils/phone_detector.py
class PhoneDetector:
    def detect(self, frame):
        # Use YOLO class_id=67 (cell phone)
        pass
```

### Add Audio Monitoring

```python
# Detect whispers or spoken answers
import pyaudio, webrtcvad
```

### REST API Mode

```bash
pip install fastapi uvicorn
# Wrap main.py detection loop in FastAPI endpoints
```

---

## ⚠️ Limitations

- Precision head pose requires dlib 68-landmark model
- Multi-person HOG may miss partially visible persons
- Very low lighting degrades all detectors
- Not a replacement for human proctors — use as a supplemental tool

---

## 📄 License

MIT License — see [LICENSE](LICENSE)
