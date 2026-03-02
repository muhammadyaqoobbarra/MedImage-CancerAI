"""
AI-Based Exam Proctoring System
================================
Real-time cheating detection using:
  1. Eye Movement Tracking
  2. Face Detection & Recognition
  3. Head Pose Estimation
  4. Multiple Person Detection

Author: Your Name
"""

import cv2
import argparse
import sys
import time
from datetime import datetime
from utils.eye_tracker import EyeTracker
from utils.face_detector import FaceDetector
from utils.head_pose import HeadPoseEstimator
from utils.multi_person import MultiPersonDetector
from utils.alert_manager import AlertManager
from utils.report_generator import ReportGenerator
from utils.logger import setup_logger

logger = setup_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI-Based Exam Proctoring System"
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--student-id", type=str, default="STU001")
    parser.add_argument("--exam-id", type=str, default="EXAM001")
    parser.add_argument("--duration", type=int, default=0,
                        help="Exam duration in minutes (0 = unlimited)")
    parser.add_argument("--save-video", type=str, default=None)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--sensitivity", choices=["low", "medium", "high"],
                        default="medium")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "="*60)
    print("   AI-BASED EXAM PROCTORING SYSTEM")
    print("="*60)
    print(f"  Student ID : {args.student_id}")
    print(f"  Exam ID    : {args.exam_id}")
    print(f"  Sensitivity: {args.sensitivity}")
    print(f"  Duration   : {'Unlimited' if args.duration == 0 else str(args.duration) + ' min'}")
    print("="*60 + "\n")

    # Initialize all detectors
    logger.info("Initializing proctoring modules...")
    sensitivity_map = {"low": 0.3, "medium": 0.5, "high": 0.7}
    sens = sensitivity_map[args.sensitivity]

    face_detector    = FaceDetector()
    eye_tracker      = EyeTracker(sensitivity=sens)
    head_pose        = HeadPoseEstimator(sensitivity=sens)
    multi_person     = MultiPersonDetector()
    alert_manager    = AlertManager(student_id=args.student_id, exam_id=args.exam_id)
    report_gen       = ReportGenerator(
        student_id=args.student_id,
        exam_id=args.exam_id,
        report_dir=args.report_dir
    )

    # Open camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        logger.error(f"Cannot open camera {args.camera}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # Video writer
    video_writer = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(
            args.save_video, fourcc, 30,
            (int(cap.get(3)), int(cap.get(4)))
        )

    start_time = time.time()
    frame_count = 0
    process_every = 2  # Process every 2nd frame

    logger.info("Proctoring session started. Press Q to end.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Frame capture failed")
                break

            frame_count += 1
            elapsed = time.time() - start_time

            # Check duration
            if args.duration > 0 and elapsed > args.duration * 60:
                logger.info("Exam duration reached. Ending session.")
                break

            display = frame.copy()
            violations = []

            if frame_count % process_every == 0:
                # 1. Face Detection
                face_results = face_detector.detect(frame)

                # 2. Multiple Person Detection
                person_results = multi_person.detect(frame)
                if person_results["violation"]:
                    violations.append(person_results["alert"])

                # 3. Eye Tracking (if face found)
                if face_results["faces"]:
                    eye_results = eye_tracker.analyze(frame, face_results)
                    if eye_results["violation"]:
                        violations.append(eye_results["alert"])

                    # 4. Head Pose Estimation
                    pose_results = head_pose.estimate(frame, face_results)
                    if pose_results["violation"]:
                        violations.append(pose_results["alert"])

                    # Draw all detections
                    draw_detections(display, face_results, eye_results, pose_results)
                else:
                    violations.append({
                        "type": "NO_FACE",
                        "message": "No face detected",
                        "severity": "HIGH"
                    })

                # Draw person detections
                draw_persons(display, person_results)

                # Process violations
                for v in violations:
                    alert_manager.trigger(v)
                    report_gen.log_violation(v, elapsed)

            # Draw HUD
            draw_hud(display, args, elapsed, alert_manager, frame_count)
            draw_alerts(display, alert_manager.get_active_alerts())

            if video_writer:
                video_writer.write(display)

            if not args.no_display:
                cv2.imshow("Exam Proctoring System", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        logger.info("Session interrupted")
    finally:
        cap.release()
        if video_writer:
            video_writer.release()
        cv2.destroyAllWindows()

        # Generate final report
        report_path = report_gen.generate(
            duration=time.time() - start_time,
            total_frames=frame_count
        )
        print(f"\n✓ Session ended. Report saved: {report_path}")
        alert_manager.print_summary()


# ──────────────────────────────────────────────
#  Drawing Helpers
# ──────────────────────────────────────────────

def draw_detections(frame, face_results, eye_results, pose_results):
    """Draw face box, eye gaze, and head pose arrows."""
    for face in face_results["faces"]:
        x, y, w, h = face["bbox"]

        # Face bounding box
        color = (0, 255, 0) if not eye_results["violation"] and not pose_results["violation"] else (0, 165, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # Eye gaze indicator
        if eye_results.get("gaze_direction"):
            gaze = eye_results["gaze_direction"]
            gaze_color = (0, 255, 255) if gaze == "CENTER" else (0, 0, 255)
            cv2.putText(frame, f"Gaze: {gaze}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, gaze_color, 1)

        # Head pose angles
        if pose_results.get("angles"):
            pitch, yaw, roll = pose_results["angles"]
            pose_text = f"P:{pitch:.0f} Y:{yaw:.0f} R:{roll:.0f}"
            cv2.putText(frame, pose_text, (x, y + h + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            # Draw pose direction arrow
            cx, cy = x + w // 2, y + h // 2
            arrow_len = 60
            import math
            dx = int(arrow_len * math.sin(math.radians(yaw)))
            dy = int(arrow_len * math.sin(math.radians(pitch)))
            cv2.arrowedLine(frame, (cx, cy), (cx + dx, cy + dy),
                            (255, 100, 0), 2, tipLength=0.3)

        # Eye landmarks
        if eye_results.get("left_eye") and eye_results.get("right_eye"):
            for pt in eye_results["left_eye"] + eye_results["right_eye"]:
                cv2.circle(frame, pt, 2, (0, 255, 255), -1)


def draw_persons(frame, person_results):
    """Draw bounding boxes for all detected persons."""
    for i, person in enumerate(person_results.get("persons", [])):
        x, y, w, h = person["bbox"]
        color = (0, 0, 255) if i > 0 else (0, 200, 0)
        label = f"Person {i+1}" + (" [EXTRA!]" if i > 0 else "")
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def draw_hud(frame, args, elapsed, alert_manager, frame_count):
    """Draw semi-transparent HUD overlay."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Top bar
    cv2.rectangle(overlay, (0, 0), (w, 50), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Time
    mins, secs = divmod(int(elapsed), 60)
    time_str = f"{mins:02d}:{secs:02d}"
    cv2.putText(frame, f"EXAM PROCTORING  |  {args.student_id}  |  {args.exam_id}",
                (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(frame, f"Time: {time_str}  |  Frame: {frame_count}  |  Q=Quit",
                (w - 350, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)

    # Violation counter
    counts = alert_manager.get_counts()
    y_start = 70
    badges = [
        ("NO FACE",  counts.get("NO_FACE", 0),    (100, 100, 255)),
        ("EYES",     counts.get("EYE_MOVEMENT", 0),(0, 200, 255)),
        ("POSE",     counts.get("HEAD_POSE", 0),   (0, 165, 255)),
        ("PERSONS",  counts.get("MULTI_PERSON", 0),(0, 0, 255)),
    ]
    bx = 10
    for label, count, color in badges:
        bg = (50, 50, 50) if count == 0 else color
        cv2.rectangle(frame, (bx, y_start), (bx + 110, y_start + 28), bg, -1)
        cv2.putText(frame, f"{label}: {count}", (bx + 5, y_start + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        bx += 120


def draw_alerts(frame, active_alerts):
    """Display flashing alert messages."""
    if not active_alerts:
        return
    h, w = frame.shape[:2]
    y = h - 20 - len(active_alerts) * 35
    for alert in active_alerts:
        color = {"HIGH": (0, 0, 255), "MEDIUM": (0, 165, 255), "LOW": (0, 255, 255)}.get(
            alert.get("severity", "MEDIUM"), (0, 165, 255)
        )
        bg = frame[y - 25:y + 5, 5:w - 5]
        if bg.size > 0:
            cv2.rectangle(frame, (5, y - 25), (w - 5, y + 5), (30, 30, 30), -1)
        cv2.putText(frame, f"⚠ {alert['message']}", (15, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y += 35


if __name__ == "__main__":
    main()
