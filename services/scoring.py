import os
import json
import time
from datetime import datetime
from typing import Dict, Any, Optional, List


class IntegrityScorer:
    """
    Evaluates real-time interview integrity score (0 – 100%).

    Advanced features over the baseline scorer:
    - Progressive penalty decay: slow → medium → fast the longer a violation persists
    - Motion burst immunity: suppresses look-away penalty for a short window after
      a fast head movement, since rapid repositioning is not cheating
    - Calibration awareness: no penalties fired while head pose is calibrating
    - Faster recovery when candidate returns quickly after a short lapse
    - Cleaner violation logging with severity escalation
    """

    STATUS_GOOD   = "GOOD"
    STATUS_MIDDLE = "MIDDLE"
    STATUS_BAD    = "BAD"

    # Progressive look-away decay tiers (score points lost per second)
    # Tier 1: 0 – 3s after grace     → gentle
    # Tier 2: 3 – 7s                 → moderate
    # Tier 3: >7s                    → aggressive
    DECAY_TIER1 = 0.8    # /s
    DECAY_TIER2 = 2.0    # /s
    DECAY_TIER3 = 4.0    # /s

    TIER1_LIMIT = 3.0    # seconds
    TIER2_LIMIT = 7.0    # seconds

    # Motion burst immunity: if yaw_velocity or pitch_velocity exceeds this
    # threshold (deg/frame), suppress look-away penalty for this duration.
    MOTION_VELOCITY_THRESHOLD = 4.0   # degrees per frame
    MOTION_IMMUNITY_DURATION  = 0.80  # seconds

    def __init__(
        self,
        event_log_path: Optional[str] = None,
        initial_score: float = 100.0,
        looking_away_grace_sec: float = 1.8,
        eyes_closed_grace_sec: float = 2.2,
        missing_face_grace_sec: float = 1.5,
    ):
        self.score = float(initial_score)
        self.looking_away_grace_sec = looking_away_grace_sec
        self.eyes_closed_grace_sec  = eyes_closed_grace_sec
        self.missing_face_grace_sec = missing_face_grace_sec

        if event_log_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            event_log_path = os.path.join(base_dir, "events", "event_log.json")
        self.event_log_path = event_log_path

        # Timers
        self.looking_away_start:   Optional[float] = None
        self.eyes_away_start:      Optional[float] = None
        self.eyes_closed_start:    Optional[float] = None
        self.missing_face_start:   Optional[float] = None
        self.multiple_faces_start: Optional[float] = None
        self.last_update_time:     float = time.time()

        # Motion burst immunity state
        self._motion_immunity_until: float = 0.0

        # For tracking how long candidate was continuously focused (for bonus recovery)
        self._focused_since: Optional[float] = None

        self.events: List[Dict[str, Any]] = []
        self._load_existing_events()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        num_faces: int,
        is_head_away: bool,
        head_direction: str,
        is_eye_away: bool,
        eye_direction: str,
        is_blinking: bool = False,
        yaw_velocity: float = 0.0,
        pitch_velocity: float = 0.0,
        head_calibrated: bool = True,
    ) -> Dict[str, Any]:
        """
        Updates scoring with all behavioral signals.

        Returns:
            dict with keys: status, score, alert_message, status_color,
                            active_violation, in_motion_burst
        """
        now = time.time()
        dt  = max(0.001, now - self.last_update_time)
        self.last_update_time = now

        alert_message    = "Normal Focus"
        active_violation = False
        in_motion_burst  = False

        # ── Check / update motion burst immunity ─────────────────────
        max_velocity = max(yaw_velocity, pitch_velocity)
        if max_velocity >= self.MOTION_VELOCITY_THRESHOLD:
            self._motion_immunity_until = now + self.MOTION_IMMUNITY_DURATION
        in_motion_burst = now < self._motion_immunity_until

        # ── 1. Face Absence ───────────────────────────────────────────
        if num_faces == 0:
            if self.missing_face_start is None:
                self.missing_face_start = now
            elapsed = now - self.missing_face_start

            if elapsed > self.missing_face_grace_sec:
                active_violation = True
                alert_message    = f"NO FACE DETECTED ({elapsed:.1f}s)"
                decay = self._progressive_decay(elapsed - self.missing_face_grace_sec,
                                                 4.0, 6.0, 8.0)
                self.score = max(0.0, self.score - decay * dt)

                if int(elapsed) % 5 == 0 and int(elapsed) > 0 and int(elapsed - dt) % 5 != 0:
                    self.log_violation("FACE_ABSENT", "HIGH",
                                       f"Candidate absent for {elapsed:.1f}s", elapsed)
        else:
            if self.missing_face_start is not None:
                dur = now - self.missing_face_start
                if dur > self.missing_face_grace_sec:
                    self.log_violation("FACE_ABSENT_RESOLVED", "MEDIUM",
                                       f"Face returned after {dur:.1f}s", dur)
                self.missing_face_start = None

        # ── 2. Multiple Faces ─────────────────────────────────────────
        if num_faces > 1:
            if self.multiple_faces_start is None:
                self.multiple_faces_start = now
                self.log_violation("MULTIPLE_FACES", "CRITICAL",
                                   f"{num_faces} faces detected in frame")
            elapsed = now - self.multiple_faces_start
            active_violation = True
            alert_message    = f"ALERT: {num_faces} FACES IN FRAME"
            decay = self._progressive_decay(elapsed, 5.0, 7.0, 9.0)
            self.score = max(0.0, self.score - decay * dt)
        else:
            self.multiple_faces_start = None

        # ── 3. Single Candidate Behavioral Analysis ───────────────────
        if num_faces == 1:
            # Skip ALL behavioral penalties during head pose calibration
            if not head_calibrated:
                alert_message = "Calibrating baseline — please look forward"
                return self._build_result(alert_message, active_violation, in_motion_burst)

            # 3a. Prolonged eye closure / sleeping
            if is_blinking:
                if self.eyes_closed_start is None:
                    self.eyes_closed_start = now
                elapsed_closed = now - self.eyes_closed_start
                if elapsed_closed > self.eyes_closed_grace_sec:
                    active_violation = True
                    alert_message    = f"PROLONGED EYE CLOSURE ({elapsed_closed:.1f}s)"
                    decay = self._progressive_decay(elapsed_closed - self.eyes_closed_grace_sec,
                                                    2.0, 3.5, 5.0)
                    self.score = max(0.0, self.score - decay * dt)
            else:
                self.eyes_closed_start = None

            # 3b. Combined gaze deviation
            is_looking_away = is_head_away or (is_eye_away and not is_blinking)
            reason = (head_direction if is_head_away
                      else (f"EYES {eye_direction}" if is_eye_away else "AWAY"))

            if is_looking_away and not in_motion_burst:
                self._focused_since = None
                if self.looking_away_start is None:
                    self.looking_away_start = now
                elapsed = now - self.looking_away_start

                if elapsed > self.looking_away_grace_sec:
                    active_violation = True
                    alert_message    = f"LOOKING AWAY ({reason}) [{elapsed:.1f}s]"
                    elapsed_past_grace = elapsed - self.looking_away_grace_sec
                    decay = self._progressive_decay(
                        elapsed_past_grace,
                        self.DECAY_TIER1, self.DECAY_TIER2, self.DECAY_TIER3
                    )
                    self.score = max(0.0, self.score - decay * dt)

                    if int(elapsed) % 4 == 0 and int(elapsed) > 0 and int(elapsed - dt) % 4 != 0:
                        severity = ("HIGH" if elapsed_past_grace > self.TIER2_LIMIT
                                    else ("MEDIUM" if elapsed_past_grace > self.TIER1_LIMIT
                                          else "LOW"))
                        self.log_violation(
                            "LOOKING_AWAY", severity,
                            f"Candidate looked away ({reason}) for {elapsed:.1f}s", elapsed
                        )

            elif is_looking_away and in_motion_burst:
                # Head is in fast motion — don't penalise, show informational message
                if self.looking_away_start is not None:
                    self.looking_away_start = None  # reset timer during burst
                alert_message = "Head Moving..."

            else:
                # Candidate is focused
                if self.looking_away_start is not None:
                    dur = now - self.looking_away_start
                    if dur > self.looking_away_grace_sec:
                        self.log_violation(
                            "LOOKING_AWAY_RESOLVED", "LOW",
                            f"Returned focus after {dur:.1f}s", dur
                        )
                    self.looking_away_start = None

                if self._focused_since is None:
                    self._focused_since = now

                # Recovery: faster the sooner they return focus
                if not active_violation and self.score < 100.0:
                    focus_duration = now - self._focused_since
                    # Slow recovery at first, ramp up after sustained focus
                    recovery_rate = 0.25 + min(0.75, focus_duration * 0.05)
                    self.score = min(100.0, self.score + recovery_rate * dt)

        # ── 4. Status Category ────────────────────────────────────────
        return self._build_result(alert_message, active_violation, in_motion_burst)

    def log_violation(self, event_type: str, severity: str, details: str, duration: float = 0.0):
        """Records an integrity violation event with timestamp."""
        record = {
            "timestamp":        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "event_type":       event_type,
            "severity":         severity,
            "duration_seconds": round(duration, 2),
            "details":          details,
            "current_score":    round(self.score, 1),
        }
        self.events.append(record)
        self._save_event_log()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _progressive_decay(
        self,
        elapsed_past_grace: float,
        tier1_rate: float,
        tier2_rate: float,
        tier3_rate: float,
    ) -> float:
        """Returns the appropriate decay rate based on how long the violation has persisted."""
        if elapsed_past_grace <= self.TIER1_LIMIT:
            return tier1_rate
        elif elapsed_past_grace <= self.TIER2_LIMIT:
            return tier2_rate
        else:
            return tier3_rate

    def _build_result(
        self, alert_message: str, active_violation: bool, in_motion_burst: bool
    ) -> Dict[str, Any]:
        """Constructs and returns the evaluation state dictionary."""
        now = time.time()
        missing_long = (
            self.missing_face_start is not None
            and now - self.missing_face_start > 3.0
        )

        if self.score >= 80.0 and not (self.multiple_faces_start or missing_long):
            status       = self.STATUS_GOOD
            status_color = (0, 220, 0)        # Green (BGR)
        elif self.score >= 50.0:
            status       = self.STATUS_MIDDLE
            status_color = (0, 200, 255)      # Amber (BGR)
        else:
            status       = self.STATUS_BAD
            status_color = (0, 0, 255)        # Red (BGR)

        return {
            "status":          status,
            "score":           round(self.score, 1),
            "alert_message":   alert_message,
            "status_color":    status_color,
            "active_violation": active_violation,
            "in_motion_burst": in_motion_burst,
        }

    def _load_existing_events(self):
        if os.path.exists(self.event_log_path):
            try:
                with open(self.event_log_path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        self.events = json.loads(content)
            except Exception:
                self.events = []

    def _save_event_log(self):
        try:
            os.makedirs(os.path.dirname(self.event_log_path), exist_ok=True)
            with open(self.event_log_path, "w", encoding="utf-8") as f:
                json.dump(self.events, f, indent=2)
        except Exception as e:
            print(f"Error saving event log: {e}")
