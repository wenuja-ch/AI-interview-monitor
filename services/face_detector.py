import os
import ctypes
from importlib import resources
from typing import List, Optional, Any, Dict
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python.core import mediapipe_c_bindings as mcb
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def _apply_windows_ctypes_patch():
    """Workaround for MediaPipe 0.10.x ctypes 'free' missing symbol on Windows."""
    if os.name == "nt":
        orig_load = mcb.load_raw_library

        def patched_load_raw_library(signatures=()):
            if mcb._shared_lib is None:
                lib_path = str(resources.files("mediapipe.tasks.c") / "libmediapipe.dll")
                mcb._shared_lib = ctypes.CDLL(lib_path)
                if not hasattr(mcb._shared_lib, "free"):
                    mcb._shared_lib.free = ctypes.cdll.msvcrt.free

            for signature in signatures:
                c_func = getattr(mcb._shared_lib, signature.func_name)
                c_func.argtypes = signature.argtypes
                c_func.restype = signature.restype

            mcb._shared_lib.free.argtypes = [ctypes.c_void_p]
            mcb._shared_lib.free.restype = None
            return mcb._shared_lib

        mcb.load_raw_library = patched_load_raw_library


_apply_windows_ctypes_patch()


class FaceDetectorService:
    """
    High-precision Face & Landmark Detector utilizing MediaPipe FaceLandmarker
    (supports 478 3D landmarks, iris tracking, and 52 facial blendshapes).
    """

    def __init__(self, model_path: Optional[str] = None, max_num_faces: int = 4):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        if model_path is None:
            landmarker_model = os.path.join(base_dir, "face_landmarker.task")
            if os.path.exists(landmarker_model):
                model_path = landmarker_model
            else:
                model_path = os.path.join(base_dir, "blaze_face_short_range.tflite")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at: {model_path}")

        self.model_path = model_path
        self.is_landmarker = model_path.endswith(".task")

        base_options = python.BaseOptions(model_asset_path=model_path)

        if self.is_landmarker:
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=True,
                num_faces=max_num_faces,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.detector = vision.FaceLandmarker.create_from_options(options)
        else:
            options = vision.FaceDetectorOptions(
                base_options=base_options,
                min_detection_confidence=0.5,
            )
            self.detector = vision.FaceDetector.create_from_options(options)

    def detect(self, bgr_frame):
        """
        Detects faces in a BGR frame and returns the result object.
        """
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        return self.detector.detect(mp_image)

    def get_face_count(self, result) -> int:
        """Returns the number of detected faces."""
        if not result:
            return 0
        if self.is_landmarker:
            return len(result.face_landmarks) if result.face_landmarks else 0
        else:
            return len(result.detections) if result.detections else 0

    def draw_faces(self, frame, result, box_color=(0, 255, 0)):
        """
        Draws face bounding boxes and landmark points on the frame.
        """
        h, w, _ = frame.shape

        if not result:
            return

        if self.is_landmarker and result.face_landmarks:
            for face_idx, landmarks in enumerate(result.face_landmarks):
                # Calculate bounding box from landmarks
                xs = [lm.x * w for lm in landmarks]
                ys = [lm.y * h for lm in landmarks]
                x_min, x_max = max(0, int(min(xs))), min(w, int(max(xs)))
                y_min, y_max = max(0, int(min(ys))), min(h, int(max(ys)))

                # Add padding
                pad_x = int((x_max - x_min) * 0.08)
                pad_y = int((y_max - y_min) * 0.12)
                x1 = max(0, x_min - pad_x)
                y1 = max(0, y_min - pad_y)
                x2 = min(w, x_max + pad_x)
                y2 = min(h, y_max + pad_y)

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                cv2.putText(
                    frame,
                    f"Candidate {face_idx + 1}" if face_idx == 0 else f"Person {face_idx + 1}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    box_color,
                    2,
                )

        elif not self.is_landmarker and hasattr(result, "detections") and result.detections:
            for detection in result.detections:
                bbox = detection.bounding_box
                x = max(0, int(bbox.origin_x))
                y = max(0, int(bbox.origin_y))
                w_box = int(bbox.width)
                h_box = int(bbox.height)

                cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), box_color, 2)

    def close(self):
        if self.detector:
            try:
                self.detector.close()
            except Exception:
                pass
            self.detector = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
