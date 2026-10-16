import cv2
import numpy as np
from collections import deque
from typing import List, Tuple, Dict, Any, Optional


class HeadPoseEstimator:
    """
    Estimates head pose orientation (Pitch, Yaw, Roll) from 3D FaceLandmarker mesh.

    Advanced features:
    - EMA (Exponential Moving Average) smoothing on Yaw/Pitch/Roll to eliminate
      per-frame jitter caused by landmark noise.
    - Startup calibration: collects ~1.5s of readings to learn the user's natural
      neutral head position; all thresholds are applied relative to that baseline.
    - Temporal vote buffer: a direction is only confirmed as "LOOKING AWAY" when
      >= 60% of the last N frames agree — prevents single noisy frames from
      triggering alerts.
    - Relaxed & combined geometric cross-check: geometry AND PnP must both agree
      before flagging a lateral look-away.
    - Emits `yaw_velocity` and `pitch_velocity` for the scorer's motion-burst
      immunity logic.
    """

    # 3D generic facial reference points in mm (Canonical 6-point model)
    MODEL_POINTS_3D = np.array([
        (0.0, 0.0, 0.0),             # Nose tip
        (0.0, -330.0, -65.0),        # Chin
        (-225.0, 170.0, -135.0),     # Right eye outer corner
        (225.0, 170.0, -135.0),      # Left eye outer corner
        (-150.0, -150.0, -125.0),    # Right mouth corner
        (150.0, -150.0, -125.0),     # Left mouth corner
    ], dtype=np.float64)

    # Vote buffer settings
    VOTE_BUFFER_LEN = 10          # frames to consider
    VOTE_MAJORITY_FRAC = 0.60     # fraction that must agree to confirm direction

    # Calibration settings
    CALIBRATION_FRAMES = 35       # ~1.4s at 25fps — frames to collect for baseline

    def __init__(
        self,
        yaw_threshold: float = 22.0,
        pitch_down_threshold: float = 18.0,
        pitch_up_threshold: float = 20.0,
        ema_alpha: float = 0.30,
    ):
        self.yaw_threshold = yaw_threshold
        self.pitch_down_threshold = pitch_down_threshold
        self.pitch_up_threshold = pitch_up_threshold
        self.ema_alpha = ema_alpha          # lower = smoother, higher = more responsive

        # EMA state
        self._ema_yaw: Optional[float] = None
        self._ema_pitch: Optional[float] = None
        self._ema_roll: Optional[float] = None

        # Previous smoothed values for velocity computation
        self._prev_yaw: Optional[float] = None
        self._prev_pitch: Optional[float] = None

        # Calibration baseline
        self._calib_buffer: List[Tuple[float, float]] = []  # (yaw, pitch) samples
        self._baseline_yaw: float = 0.0
        self._baseline_pitch: float = 0.0
        self._calibrated: bool = False

        # Temporal vote buffer for direction stability
        self._vote_buffer: deque = deque(maxlen=self.VOTE_BUFFER_LEN)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def estimate_pose(
        self, landmarks: List[Any], frame_width: int, frame_height: int
    ) -> Dict[str, Any]:
        """
        Estimates head pose from landmarks.
        Supports 478 MediaPipe FaceMesh landmarks and 6-point keypoints.

        Returns dict with keys:
            direction, is_looking_away, yaw, pitch, roll,
            smoothed_yaw, smoothed_pitch, yaw_velocity, pitch_velocity,
            nose_pt, calibrated
        """
        _default = self._default_result(frame_width, frame_height)
        if not landmarks or len(landmarks) < 6:
            self._vote_buffer.append("FORWARD")
            return _default

        pts_2d = self._extract_2d_points(landmarks, frame_width, frame_height)
        nose_pt = (int(pts_2d[0][0]), int(pts_2d[0][1]))

        # ── Solve PnP ──────────────────────────────────────────────────
        image_points = np.array(pts_2d, dtype=np.float64)
        focal_length = frame_width
        center = (frame_width / 2.0, frame_height / 2.0)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rvec, tvec = cv2.solvePnP(
            self.MODEL_POINTS_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        raw_yaw, raw_pitch, raw_roll = 0.0, 0.0, 0.0
        if success:
            rmat, _ = cv2.Rodrigues(rvec)
            angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
            raw_p, raw_y, raw_r = angles[0], angles[1], angles[2]
            raw_pitch = (180.0 - raw_p) if raw_p > 90 else -raw_p
            raw_yaw = raw_y
            raw_roll = raw_r

        # ── EMA Smoothing ──────────────────────────────────────────────
        smooth_yaw, smooth_pitch, smooth_roll = self._apply_ema(raw_yaw, raw_pitch, raw_roll)

        # ── Velocity (degrees per frame) ───────────────────────────────
        yaw_velocity = abs(smooth_yaw - self._prev_yaw) if self._prev_yaw is not None else 0.0
        pitch_velocity = abs(smooth_pitch - self._prev_pitch) if self._prev_pitch is not None else 0.0
        self._prev_yaw = smooth_yaw
        self._prev_pitch = smooth_pitch

        # ── Calibration Baseline ───────────────────────────────────────
        if not self._calibrated:
            self._calib_buffer.append((smooth_yaw, smooth_pitch))
            if len(self._calib_buffer) >= self.CALIBRATION_FRAMES:
                ys = [s[0] for s in self._calib_buffer]
                ps = [s[1] for s in self._calib_buffer]
                self._baseline_yaw = float(np.median(ys))
                self._baseline_pitch = float(np.median(ps))
                self._calibrated = True
            # During calibration we never flag look-away
            self._vote_buffer.append("FORWARD")
            return {
                "direction": "CALIBRATING",
                "is_looking_away": False,
                "yaw": raw_yaw,
                "pitch": raw_pitch,
                "roll": raw_roll,
                "smoothed_yaw": smooth_yaw,
                "smoothed_pitch": smooth_pitch,
                "yaw_velocity": yaw_velocity,
                "pitch_velocity": pitch_velocity,
                "nose_pt": nose_pt,
                "calibrated": False,
            }

        # ── Deviation relative to personal baseline ────────────────────
        rel_yaw = smooth_yaw - self._baseline_yaw
        rel_pitch = smooth_pitch - self._baseline_pitch

        # ── Geometric cross-check (relaxed, used as secondary signal) ──
        nose = pts_2d[0]
        r_eye = pts_2d[2]
        l_eye = pts_2d[3]
        dist_r = abs(nose[0] - r_eye[0])
        dist_l = abs(nose[0] - l_eye[0])
        total_eye_span = dist_r + dist_l + 1e-6
        geom_yaw_ratio = (dist_r - dist_l) / total_eye_span  # + means facing left

        # ── Instantaneous direction (single-frame raw label) ───────────
        instant_dir = self._classify_direction(rel_yaw, rel_pitch, geom_yaw_ratio)

        # ── Temporal vote: only confirm if majority of recent frames agree ──
        self._vote_buffer.append(instant_dir)
        confirmed_dir = self._get_voted_direction()

        is_looking_away = (confirmed_dir != "FORWARD")

        return {
            "direction": confirmed_dir,
            "is_looking_away": is_looking_away,
            "yaw": raw_yaw,
            "pitch": raw_pitch,
            "roll": raw_roll,
            "smoothed_yaw": smooth_yaw,
            "smoothed_pitch": smooth_pitch,
            "rel_yaw": rel_yaw,
            "rel_pitch": rel_pitch,
            "yaw_velocity": yaw_velocity,
            "pitch_velocity": pitch_velocity,
            "nose_pt": nose_pt,
            "calibrated": True,
        }

    def draw_pose_info(self, frame, pose_info: Dict[str, Any]):
        """Draws direction arrow from candidate's nose, plus calibration indicator."""
        nose_x, nose_y = pose_info["nose_pt"]
        direction = pose_info["direction"]

        # Calibration in progress indicator
        if direction == "CALIBRATING":
            progress = min(1.0, len(self._calib_buffer) / self.CALIBRATION_FRAMES)
            bar_w = 80
            bar_h = 8
            cv2.rectangle(frame, (nose_x - bar_w // 2, nose_y + 15),
                          (nose_x + bar_w // 2, nose_y + 15 + bar_h), (50, 50, 50), -1)
            cv2.rectangle(frame, (nose_x - bar_w // 2, nose_y + 15),
                          (nose_x - bar_w // 2 + int(progress * bar_w), nose_y + 15 + bar_h),
                          (0, 215, 255), -1)
            cv2.putText(frame, "CALIBRATING", (nose_x - 40, nose_y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 215, 255), 1)
            return

        color = (0, 255, 0) if direction == "FORWARD" else (0, 100, 255)

        dx, dy = 0, 0
        if direction == "LOOKING LEFT":
            dx = 38
        elif direction == "LOOKING RIGHT":
            dx = -38
        elif direction == "LOOKING DOWN":
            dy = 38
        elif direction == "LOOKING UP":
            dy = -38

        if dx != 0 or dy != 0:
            cv2.arrowedLine(
                frame,
                (nose_x, nose_y),
                (nose_x + dx, nose_y + dy),
                color, 2, tipLength=0.35,
            )
        else:
            cv2.circle(frame, (nose_x, nose_y), 4, (0, 255, 0), -1)

    def draw_debug_overlay(self, frame, pose_info: Dict[str, Any]):
        """Draws a compact debug panel showing smoothed angles and vote state."""
        h, w = frame.shape[:2]
        x0, y0 = 10, h - 80
        lines = [
            f"Yaw(r):{pose_info.get('rel_yaw', 0):+.1f}  Pitch(r):{pose_info.get('rel_pitch', 0):+.1f}",
            f"Vel Y:{pose_info.get('yaw_velocity', 0):.1f}  Vel P:{pose_info.get('pitch_velocity', 0):.1f}",
            f"Votes: {list(self._vote_buffer)[-6:]}",
        ]
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (x0, y0 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 255, 180), 1)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _apply_ema(self, yaw: float, pitch: float, roll: float) -> Tuple[float, float, float]:
        """Updates and returns EMA-smoothed yaw, pitch, roll."""
        α = self.ema_alpha
        if self._ema_yaw is None:
            self._ema_yaw, self._ema_pitch, self._ema_roll = yaw, pitch, roll
        else:
            self._ema_yaw = α * yaw + (1 - α) * self._ema_yaw
            self._ema_pitch = α * pitch + (1 - α) * self._ema_pitch
            self._ema_roll = α * roll + (1 - α) * self._ema_roll
        return self._ema_yaw, self._ema_pitch, self._ema_roll

    def _classify_direction(self, rel_yaw: float, rel_pitch: float, geom_ratio: float) -> str:
        """
        Classifies head direction from relative smoothed angles and geometry.
        Lateral classification requires BOTH PnP yaw AND geometry to agree (AND gate).
        Vertical classification uses PnP pitch only.
        """
        pnp_left = rel_yaw > self.yaw_threshold
        pnp_right = rel_yaw < -self.yaw_threshold
        geo_left = geom_ratio > 0.30    # nose shifted toward left → face turned left
        geo_right = geom_ratio < -0.30  # nose shifted toward right → face turned right

        # Lateral: require PnP AND geometry to agree (reduces false positives greatly)
        if pnp_left and geo_left:
            return "LOOKING LEFT"
        if pnp_right and geo_right:
            return "LOOKING RIGHT"

        # Vertical: PnP pitch only (no good geometric proxy for vertical)
        if rel_pitch < -self.pitch_down_threshold:
            return "LOOKING DOWN"
        if rel_pitch > self.pitch_up_threshold:
            return "LOOKING UP"

        return "FORWARD"

    def _get_voted_direction(self) -> str:
        """
        Returns the direction confirmed by majority vote in the buffer.
        Falls back to FORWARD if no away-direction reaches the majority threshold.
        """
        if not self._vote_buffer:
            return "FORWARD"

        n = len(self._vote_buffer)
        counts: Dict[str, int] = {}
        for d in self._vote_buffer:
            counts[d] = counts.get(d, 0) + 1

        # Find the most-voted away direction (skip FORWARD for this check)
        away_dirs = {k: v for k, v in counts.items() if k != "FORWARD" and k != "CALIBRATING"}
        if away_dirs:
            best_dir, best_count = max(away_dirs.items(), key=lambda x: x[1])
            if best_count / n >= self.VOTE_MAJORITY_FRAC:
                return best_dir

        return "FORWARD"

    def _extract_2d_points(self, landmarks: List[Any], w: int, h: int) -> List[Tuple[float, float]]:
        """Extracts the 6 canonical 2D points from landmarks."""
        if len(landmarks) >= 478:
            indices = [1, 152, 33, 263, 61, 291]
            return [(landmarks[i].x * w, landmarks[i].y * h) for i in indices]
        else:
            return [
                (landmarks[2].x * w, landmarks[2].y * h),
                (landmarks[3].x * w, (landmarks[3].y + 0.05) * h),
                (landmarks[0].x * w, landmarks[0].y * h),
                (landmarks[1].x * w, landmarks[1].y * h),
                (landmarks[3].x * w - 15, landmarks[3].y * h),
                (landmarks[3].x * w + 15, landmarks[3].y * h),
            ]

    def _default_result(self, w: int, h: int) -> Dict[str, Any]:
        return {
            "direction": "FORWARD",
            "is_looking_away": False,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "smoothed_yaw": 0.0,
            "smoothed_pitch": 0.0,
            "rel_yaw": 0.0,
            "rel_pitch": 0.0,
            "yaw_velocity": 0.0,
            "pitch_velocity": 0.0,
            "nose_pt": (w // 2, h // 2),
            "calibrated": self._calibrated,
        }
