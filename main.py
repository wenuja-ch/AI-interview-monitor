import cv2
import sys
import numpy as np
from services.face_detector import FaceDetectorService
from services.head_pose import HeadPoseEstimator
from services.eye_tracker import EyeTrackerService
from services.scoring import IntegrityScorer


def draw_hud(frame, eval_state, pose_info, eye_info, num_faces, debug_mode: bool = False):
    """
    Renders a modern, translucent proctoring dashboard overlay on the frame.
    Displays Status (GOOD, MIDDLE, BAD), Trust Score meter, Head Pose, Eye Gaze,
    and an optional debug panel (toggle with 'd').
    """
    h, w, _ = frame.shape

    # 1. Top Panel Background (Translucent Dark Bar)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 110), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.84, frame, 0.16, 0, frame)

    status       = eval_state["status"]
    score        = eval_state["score"]
    status_color = eval_state["status_color"]
    alert_msg    = eval_state["alert_message"]
    head_dir     = pose_info.get("direction", "UNKNOWN")
    eye_dir      = eye_info.get("gaze_direction", "UNKNOWN")
    calibrated   = pose_info.get("calibrated", True)
    in_burst     = eval_state.get("in_motion_burst", False)

    # 2. Status Badge (Pill)
    badge_text = f"STATUS: {status}"
    (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_DUPLEX, 0.75, 2)
    bx1, by1 = 20, 16
    bx2, by2 = bx1 + tw + 24, by1 + th + 18

    cv2.rectangle(frame, (bx1, by1), (bx2, by2), status_color, -1)
    text_color = (0, 0, 0) if status in ("GOOD", "MIDDLE") else (255, 255, 255)
    cv2.putText(frame, badge_text, (bx1 + 12, by2 - 9),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, text_color, 2)

    # 3. Trust Score & Progress Bar
    score_label = f"Trust Score: {score:.1f}%"
    cv2.putText(frame, score_label, (bx2 + 25, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 1)

    bar_x, bar_y, bar_w, bar_h = bx2 + 25, 48, 180, 14
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 65), -1)
    filled_w = int((score / 100.0) * bar_w)
    if filled_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_w, bar_y + bar_h), status_color, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (120, 120, 125), 1)

    # Calibration notice (replaces score bar label while uncalibrated)
    if not calibrated:
        cv2.putText(frame, "Calibrating... look forward", (bar_x, bar_y + bar_h + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 215, 255), 1)

    # Motion burst indicator (small icon)
    if in_burst:
        cv2.putText(frame, "~ Moving ~", (bar_x, bar_y + bar_h + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1)

    # 4. Right-side Metrics
    head_color = (0, 220, 0) if head_dir in ("FORWARD", "CALIBRATING") else (0, 160, 255)
    eye_color  = (0, 220, 0) if eye_dir == "CENTER" else (0, 160, 255)
    if eye_dir == "BLINK / CLOSED":
        eye_color = (0, 215, 255)

    metric_x = max(bar_x + bar_w + 30, w - 290)
    cv2.putText(frame, f"Head: {head_dir}",  (metric_x, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, head_color, 1)
    cv2.putText(frame, f"Eyes: {eye_dir}",   (metric_x, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, eye_color, 1)
    cv2.putText(frame, f"Faces: {num_faces}", (metric_x, 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 210, 210), 1)

    # 5. Dynamic Warning Banner (active violation)
    if eval_state.get("active_violation", False):
        alert_w = min(w - 40, max(420, len(alert_msg) * 14 + 40))
        ax1 = (w - alert_w) // 2
        ay1, ay2 = 118, 156

        alert_ov = frame.copy()
        cv2.rectangle(alert_ov, (ax1, ay1), (ax1 + alert_w, ay2), (0, 0, 160), -1)
        cv2.addWeighted(alert_ov, 0.75, frame, 0.25, 0, frame)
        cv2.rectangle(frame, (ax1, ay1), (ax1 + alert_w, ay2), (0, 50, 255), 2)

        (atw, ath), _ = cv2.getTextSize(alert_msg, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
        cv2.putText(frame, alert_msg,
                    (ax1 + (alert_w - atw) // 2, ay1 + 27),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

    # 6. Footer
    footer = "Press 'q'/'Esc' to exit  |  'd' toggles debug panel  |  Events → events/event_log.json"
    cv2.putText(frame, footer, (15, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (140, 140, 140), 1)

    # 7. Debug Overlay Panel (optional)
    if debug_mode:
        _draw_debug_panel(frame, pose_info, eye_info, eval_state)


def _draw_debug_panel(frame, pose_info, eye_info, eval_state):
    """Renders a semi-transparent debug panel in the bottom-right corner."""
    h, w = frame.shape[:2]
    pw, ph = 280, 120
    px1, py1 = w - pw - 10, h - ph - 30
    px2, py2 = w - 10, h - 30

    dbg_ov = frame.copy()
    cv2.rectangle(dbg_ov, (px1, py1), (px2, py2), (10, 10, 20), -1)
    cv2.addWeighted(dbg_ov, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (px1, py1), (px2, py2), (80, 80, 90), 1)

    ry  = pose_info.get("rel_yaw", 0.0)
    rp  = pose_info.get("rel_pitch", 0.0)
    vy  = pose_info.get("yaw_velocity", 0.0)
    vp  = pose_info.get("pitch_velocity", 0.0)
    sy  = pose_info.get("smoothed_yaw", 0.0)
    sp  = pose_info.get("smoothed_pitch", 0.0)
    hr  = eye_info.get("horizontal_ratio", 0.5)
    vr  = eye_info.get("vertical_ratio", 0.5)
    burst = eval_state.get("in_motion_burst", False)

    lines = [
        "── DEBUG ──────────────────────",
        f"Yaw(raw):{sy:+.1f}°  Rel:{ry:+.1f}°",
        f"Pitch(raw):{sp:+.1f}°  Rel:{rp:+.1f}°",
        f"Vel Yaw:{vy:.2f}  Vel Pitch:{vp:.2f}",
        f"IrisH:{hr:.3f}  IrisV:{vr:.3f}",
        f"Motion Burst: {'YES' if burst else 'no'}",
    ]
    for i, line in enumerate(lines):
        color = (0, 215, 255) if i == 0 else (180, 255, 200)
        cv2.putText(frame, line, (px1 + 6, py1 + 16 + i * 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1)


def main():
    window_name = "AI Interview Monitoring & Eye Tracking System"
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        sys.exit(1)

    debug_mode = False

    try:
        with FaceDetectorService() as detector:
            pose_estimator = HeadPoseEstimator()
            eye_tracker    = EyeTrackerService()
            scorer         = IntegrityScorer()

            print("=========================================================")
            print("  AI INTERVIEW MONITORING & EYE GAZE PROCTORING SYSTEM")
            print("  - Face Presence & Multi-Person Detection")
            print("  - 3D Head Pose with EMA Smoothing & Calibration Baseline")
            print("  - Temporal Vote Buffers (head + gaze) — anti-jitter")
            print("  - Motion Burst Immunity — fast movement = no penalty")
            print("  - Progressive Score Decay (slow -> medium -> fast)")
            print("  - Eye Gaze & Iris Tracking with Blink Debounce")
            print("=========================================================")
            print("Press 'q' or 'Esc' to exit.  Press 'd' to toggle debug.\n")

            while True:
                success, frame = cap.read()
                if not success:
                    print("Failed to capture frame. Exiting...")
                    break

                h, w, _ = frame.shape
                results   = detector.detect(frame)
                num_faces = detector.get_face_count(results)

                pose_info = {
                    "direction":      "FORWARD" if num_faces == 1 else ("NO FACE" if num_faces == 0 else "MULTIPLE FACES"),
                    "is_looking_away": False,
                    "yaw_velocity":   0.0,
                    "pitch_velocity": 0.0,
                    "calibrated":     True,
                }
                eye_info = {
                    "gaze_direction": "CENTER" if num_faces == 1 else "N/A",
                    "is_looking_away": False,
                    "is_blinking":    False,
                }

                if num_faces >= 1:
                    if detector.is_landmarker and results.face_landmarks:
                        primary_lm  = results.face_landmarks[0]
                        blendshapes = results.face_blendshapes[0] if results.face_blendshapes else None

                        # 1. Estimate 3D Head Pose (with EMA + vote buffer + calibration)
                        pose_info = pose_estimator.estimate_pose(primary_lm, w, h)

                        # 2. Track Eye Gaze & Iris (with EMA + vote buffer)
                        eye_info = eye_tracker.analyze_eyes(primary_lm, blendshapes, w, h)

                # Update scoring with velocity and calibration state
                eval_state = scorer.update(
                    num_faces       = num_faces,
                    is_head_away    = pose_info.get("is_looking_away", False),
                    head_direction  = pose_info.get("direction", "UNKNOWN"),
                    is_eye_away     = eye_info.get("is_looking_away", False),
                    eye_direction   = eye_info.get("gaze_direction", "UNKNOWN"),
                    is_blinking     = eye_info.get("is_blinking", False),
                    yaw_velocity    = pose_info.get("yaw_velocity", 0.0),
                    pitch_velocity  = pose_info.get("pitch_velocity", 0.0),
                    head_calibrated = pose_info.get("calibrated", True),
                )

                # Visual overlays
                if num_faces > 0:
                    box_color = eval_state["status_color"]
                    detector.draw_faces(frame, results, box_color=box_color)

                    if num_faces == 1:
                        if "nose_pt" in pose_info:
                            pose_estimator.draw_pose_info(frame, pose_info)
                        eye_tracker.draw_eye_overlay(frame, eye_info)

                # HUD dashboard
                draw_hud(frame, eval_state, pose_info, eye_info, num_faces, debug_mode)

                cv2.imshow(window_name, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("d"), ord("D")):
                    debug_mode = not debug_mode

                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

    except KeyboardInterrupt:
        print("\nApplication interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        print("Application closed successfully.")


if __name__ == "__main__":
    main()