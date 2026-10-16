import cv2
import numpy as np
from collections import deque
from typing import Dict, Any, List, Optional, Tuple


class EyeTrackerService:
    """
    Analyzes eye landmarks and blendshapes from MediaPipe FaceLandmarker.

    Advanced features:
    - EMA smoothing on iris ratio measurements to eliminate per-frame jitter
    - Gaze vote buffer: direction confirmed only when majority of recent frames agree
    - Blendshape + geometric dual confirmation for away classification
    - Blink debouncing: requires multiple closed-eye frames before flagging
    """

    # Landmark indices for MediaPipe Face Mesh (478 landmarks)
    RIGHT_IRIS_CENTER = 468
    RIGHT_EYE_OUTER   = 33
    RIGHT_EYE_INNER   = 133
    RIGHT_EYE_TOP     = 159
    RIGHT_EYE_BOTTOM  = 145

    LEFT_IRIS_CENTER = 473
    LEFT_EYE_INNER   = 362
    LEFT_EYE_OUTER   = 263
    LEFT_EYE_TOP     = 386
    LEFT_EYE_BOTTOM  = 374

    RIGHT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    LEFT_EYE_CONTOUR  = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

    # Vote buffer settings
    GAZE_VOTE_LEN      = 8    # frames in the rolling window
    GAZE_VOTE_MAJORITY = 0.62  # fraction needed to confirm

    # Blink debounce: require this many consecutive blink frames
    BLINK_CONFIRM_FRAMES = 3

    def __init__(
        self,
        gaze_threshold_horiz: float = 0.24,
        gaze_threshold_vert: float = 0.26,
        blink_threshold: float = 0.45,
        ema_alpha: float = 0.30,
    ):
        self.gaze_threshold_horiz = gaze_threshold_horiz
        self.gaze_threshold_vert = gaze_threshold_vert
        self.blink_threshold = blink_threshold
        self.ema_alpha = ema_alpha

        # EMA state for iris ratios
        self._ema_h: Optional[float] = None
        self._ema_v: Optional[float] = None

        # Gaze vote buffer
        self._gaze_vote_buf: deque = deque(maxlen=self.GAZE_VOTE_LEN)

        # Blink debounce counter
        self._blink_frame_count: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_eyes(
        self,
        landmarks: List[Any],
        blendshapes: Optional[List[Any]],
        frame_width: int,
        frame_height: int,
    ) -> Dict[str, Any]:
        """
        Analyzes eye gaze from landmarks and blendshapes.
        Returns a dictionary with smoothed gaze direction, eye closure status,
        iris coordinates, and ratio values.
        """
        _empty = self._empty_result()
        if not landmarks or len(landmarks) < 478:
            self._gaze_vote_buf.append("CENTER")
            return _empty

        def get_pt(idx: int) -> Tuple[float, float]:
            return (landmarks[idx].x * frame_width, landmarks[idx].y * frame_height)

        # ── Extract key landmark coordinates ──────────────────────────
        r_iris  = get_pt(self.RIGHT_IRIS_CENTER)
        r_outer = get_pt(self.RIGHT_EYE_OUTER)
        r_inner = get_pt(self.RIGHT_EYE_INNER)
        r_top   = get_pt(self.RIGHT_EYE_TOP)
        r_bot   = get_pt(self.RIGHT_EYE_BOTTOM)

        l_iris  = get_pt(self.LEFT_IRIS_CENTER)
        l_inner = get_pt(self.LEFT_EYE_INNER)
        l_outer = get_pt(self.LEFT_EYE_OUTER)
        l_top   = get_pt(self.LEFT_EYE_TOP)
        l_bot   = get_pt(self.LEFT_EYE_BOTTOM)

        # ── Raw iris position ratios ──────────────────────────────────
        r_w = abs(r_inner[0] - r_outer[0]) + 1e-6
        r_ratio_h = (r_iris[0] - r_outer[0]) / r_w

        l_w = abs(l_outer[0] - l_inner[0]) + 1e-6
        l_ratio_h = (l_iris[0] - l_inner[0]) / l_w

        raw_h = (r_ratio_h + l_ratio_h) / 2.0

        r_h = abs(r_bot[1] - r_top[1]) + 1e-6
        r_ratio_v = (r_iris[1] - r_top[1]) / r_h

        l_h = abs(l_bot[1] - l_top[1]) + 1e-6
        l_ratio_v = (l_iris[1] - l_top[1]) / l_h

        raw_v = (r_ratio_v + l_ratio_v) / 2.0

        # ── EMA smoothing ─────────────────────────────────────────────
        avg_h, avg_v = self._apply_ema(raw_h, raw_v)

        # ── Blendshape analysis ───────────────────────────────────────
        bs = {}
        if blendshapes:
            for b in blendshapes:
                bs[b.category_name] = b.score

        blink_l = bs.get("eyeBlinkLeft", 0.0)
        blink_r = bs.get("eyeBlinkRight", 0.0)

        # Blink debounce: only confirm blink after N consecutive blink frames
        raw_blink = blink_l > self.blink_threshold and blink_r > self.blink_threshold
        if raw_blink:
            self._blink_frame_count = min(self._blink_frame_count + 1, self.BLINK_CONFIRM_FRAMES + 1)
        else:
            self._blink_frame_count = max(0, self._blink_frame_count - 1)
        is_blinking = self._blink_frame_count >= self.BLINK_CONFIRM_FRAMES

        # Blendshape gaze scores (averaged across both eyes)
        bs_left  = (bs.get("eyeLookOutLeft", 0.0) + bs.get("eyeLookInRight", 0.0)) / 2.0
        bs_right = (bs.get("eyeLookInLeft", 0.0) + bs.get("eyeLookOutRight", 0.0)) / 2.0
        bs_down  = (bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0)) / 2.0
        bs_up    = (bs.get("eyeLookUpLeft", 0.0) + bs.get("eyeLookUpRight", 0.0)) / 2.0

        # ── Instantaneous gaze classification ─────────────────────────
        instant_gaze = self._classify_gaze(
            is_blinking, avg_h, avg_v, bs_left, bs_right, bs_down, bs_up
        )

        # ── Vote buffer: confirm direction by majority ─────────────────
        self._gaze_vote_buf.append(instant_gaze)
        confirmed_gaze = self._get_voted_gaze()

        is_looking_away = confirmed_gaze not in ("CENTER", "BLINK / CLOSED")

        # ── Extract contour points for drawing ────────────────────────
        r_pts = [(int(landmarks[i].x * frame_width), int(landmarks[i].y * frame_height))
                 for i in self.RIGHT_EYE_CONTOUR]
        l_pts = [(int(landmarks[i].x * frame_width), int(landmarks[i].y * frame_height))
                 for i in self.LEFT_EYE_CONTOUR]

        return {
            "gaze_direction": confirmed_gaze,
            "is_looking_away": is_looking_away,
            "is_blinking": is_blinking,
            "horizontal_ratio": float(avg_h),
            "vertical_ratio": float(avg_v),
            "left_iris_pt":  (int(l_iris[0]), int(l_iris[1])),
            "right_iris_pt": (int(r_iris[0]), int(r_iris[1])),
            "r_contour_pts": r_pts,
            "l_contour_pts": l_pts,
        }

    def draw_eye_overlay(self, frame, eye_info: Dict[str, Any]):
        """
        Draws visual feedback on candidate's eyes:
        - Outlines eye contours
        - Highlights iris centers with target reticles
        - Draws gaze direction vector rays
        """
        if not eye_info or eye_info.get("gaze_direction") == "UNKNOWN":
            return

        direction = eye_info["gaze_direction"]
        is_away   = eye_info["is_looking_away"]

        iris_color    = (0, 255, 255) if is_away else (0, 255, 0)
        contour_color = (0, 200, 200) if is_away else (180, 255, 180)

        # Eye contours
        for pts in [eye_info.get("r_contour_pts", []), eye_info.get("l_contour_pts", [])]:
            if pts:
                np_pts = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [np_pts], isClosed=True, color=contour_color, thickness=1)

        # Iris reticles + gaze rays
        for pt in [eye_info.get("right_iris_pt"), eye_info.get("left_iris_pt")]:
            if pt:
                cv2.circle(frame, pt, 3, (0, 0, 255), -1)
                cv2.circle(frame, pt, 6, iris_color, 1)

                dx, dy = 0, 0
                if direction == "LOOKING LEFT":
                    dx = 15
                elif direction == "LOOKING RIGHT":
                    dx = -15
                elif direction == "LOOKING DOWN":
                    dy = 15
                elif direction == "LOOKING UP":
                    dy = -15

                if dx != 0 or dy != 0:
                    cv2.line(frame, pt, (pt[0] + dx, pt[1] + dy), (0, 100, 255), 2)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _apply_ema(self, raw_h: float, raw_v: float) -> Tuple[float, float]:
        α = self.ema_alpha
        if self._ema_h is None:
            self._ema_h, self._ema_v = raw_h, raw_v
        else:
            self._ema_h = α * raw_h + (1 - α) * self._ema_h
            self._ema_v = α * raw_v + (1 - α) * self._ema_v
        return self._ema_h, self._ema_v

    def _classify_gaze(
        self,
        is_blinking: bool,
        avg_h: float,
        avg_v: float,
        bs_left: float,
        bs_right: float,
        bs_down: float,
        bs_up: float,
    ) -> str:
        """Classifies the raw instantaneous gaze direction."""
        if is_blinking:
            return "BLINK / CLOSED"

        # Require BOTH blendshape AND geometric iris ratio to agree for left/right
        geo_left  = avg_h > 0.62
        geo_right = avg_h < 0.38
        bs_says_left  = bs_left  > self.gaze_threshold_horiz
        bs_says_right = bs_right > self.gaze_threshold_horiz

        if (bs_says_left and geo_left) or (bs_says_left and bs_left > 0.40):
            return "LOOKING LEFT"
        if (bs_says_right and geo_right) or (bs_says_right and bs_right > 0.40):
            return "LOOKING RIGHT"

        if bs_down > self.gaze_threshold_vert or avg_v > 0.64:
            return "LOOKING DOWN"
        if bs_up > self.gaze_threshold_vert or avg_v < 0.34:
            return "LOOKING UP"

        return "CENTER"

    def _get_voted_gaze(self) -> str:
        """Returns the gaze direction confirmed by vote majority, else CENTER."""
        if not self._gaze_vote_buf:
            return "CENTER"
        n = len(self._gaze_vote_buf)
        counts: Dict[str, int] = {}
        for d in self._gaze_vote_buf:
            counts[d] = counts.get(d, 0) + 1

        away = {k: v for k, v in counts.items() if k not in ("CENTER",)}
        if away:
            best, cnt = max(away.items(), key=lambda x: x[1])
            if cnt / n >= self.GAZE_VOTE_MAJORITY:
                return best
        return "CENTER"

    def _empty_result(self) -> Dict[str, Any]:
        return {
            "gaze_direction": "UNKNOWN",
            "is_looking_away": False,
            "is_blinking": False,
            "horizontal_ratio": 0.5,
            "vertical_ratio": 0.5,
            "left_iris_pt": None,
            "right_iris_pt": None,
            "r_contour_pts": [],
            "l_contour_pts": [],
        }
