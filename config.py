"""
Proctoring System Configuration
================================
Edit this file to tune detection parameters.
"""

# ──────────────────────────────────────────────
#  Sensitivity Presets (override individual vals below)
# ──────────────────────────────────────────────
SENSITIVITY_PRESETS = {
    "low":    {"gaze_frames": 25, "pose_yaw": 40, "pose_pitch": 35, "absent_frames": 45},
    "medium": {"gaze_frames": 15, "pose_yaw": 25, "pose_pitch": 20, "absent_frames": 30},
    "high":   {"gaze_frames":  8, "pose_yaw": 15, "pose_pitch": 12, "absent_frames": 15},
}

# ──────────────────────────────────────────────
#  Eye Tracking
# ──────────────────────────────────────────────
EYE = {
    "ear_threshold":    0.22,   # Below this = eyes closed
    "closed_max_frames": 15,    # Sustained closure alert threshold
    "away_gaze_weight": 1.0,    # Score weight per away-gaze frame
    "blink_rate_max":   25,     # Blinks/min above this is suspicious
}

# ──────────────────────────────────────────────
#  Head Pose
# ──────────────────────────────────────────────
HEAD_POSE = {
    "yaw_degrees":   25,    # Left/right threshold
    "pitch_degrees": 20,    # Up/down threshold
    "roll_degrees":  30,    # Tilt threshold
    "consec_frames": 10,    # Consecutive frames before alert
}

# ──────────────────────────────────────────────
#  Face Detection
# ──────────────────────────────────────────────
FACE = {
    "min_confidence":    0.5,
    "absent_frames":     30,    # Frames without face before alert
}

# ──────────────────────────────────────────────
#  Multiple Person
# ──────────────────────────────────────────────
MULTI_PERSON = {
    "min_confidence":  0.4,
    "alert_frames":    3,       # Consecutive detections before alert
    "nms_threshold":   0.4,
}

# ──────────────────────────────────────────────
#  Alerts
# ──────────────────────────────────────────────
ALERTS = {
    "cooldowns": {              # Seconds between repeated alerts of same type
        "NO_FACE":      5,
        "EYE_MOVEMENT": 8,
        "HEAD_POSE":    8,
        "MULTI_PERSON": 10,
    },
    "escalation_count": 5,     # Repeat violations before severity escalation
}

# ──────────────────────────────────────────────
#  Camera
# ──────────────────────────────────────────────
CAMERA = {
    "width":       1280,
    "height":      720,
    "fps":         30,
    "process_every": 2,         # Process every N frames (perf optimization)
}

# ──────────────────────────────────────────────
#  Models
# ──────────────────────────────────────────────
MODELS = {
    "dlib_predictor": "models/shape_predictor_68_face_landmarks.dat",
    "yolo_weights":   "models/yolov3-tiny.weights",
    "yolo_config":    "models/yolov3-tiny.cfg",
    "dnn_proto":      "models/deploy.prototxt",
    "dnn_model":      "models/res10_300x300_ssd_iter_140000.caffemodel",
}
