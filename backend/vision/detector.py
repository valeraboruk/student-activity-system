import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ultralytics import YOLO


class StudentDetector:
    def __init__(self):
        self.yolo_model = YOLO("yolov8n.pt")
        base_options = python.BaseOptions(model_asset_path="models/face_landmarker.task")
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.1,
            min_face_presence_confidence=0.1
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def analyze_frame(self, frame):
        h_orig, w_orig, _ = frame.shape
        suspicious_students_count = 0

        results = self.yolo_model(frame, classes=[0], verbose=False)

        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                pad_x, pad_y = 30, 40
                x1 = max(0, x1 - pad_x)
                y1 = max(0, y1 - pad_y)
                x2 = min(w_orig, x2 + pad_x)
                y2_crop = min(h_orig, y2)

                if x2 - x1 < 20 or y2_crop - y1 < 20:
                    continue

                person_crop = frame[y1:y2_crop, x1:x2]
                rgb_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
                rgb_crop = np.ascontiguousarray(rgb_crop)

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_crop)
                mp_result = self.landmarker.detect(mp_image)

                direction = "FORWARD"
                color = (0, 255, 0)

                if mp_result.face_landmarks:
                    crop_h, crop_w, _ = person_crop.shape
                    landmarks = mp_result.face_landmarks[0]
                    direction = estimate_head_direction(landmarks, crop_w, crop_h)
                else:
                    direction = "HIDDEN / DOWN"
                if direction in ["LEFT", "RIGHT", "DOWN", "HIDDEN / DOWN"]:
                    suspicious_students_count += 1
                    color = (0, 0, 255)  # Красный
                cv2.rectangle(frame, (x1, y1), (x2, y2_crop), color, 2)
                cv2.putText(frame, direction, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        suspicious_frame = suspicious_students_count > 0
        if suspicious_frame:
            cv2.putText(frame, "WARNING: SUSPICIOUS ACTIVITY", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        return frame, suspicious_frame


def estimate_head_direction(landmarks, w, h):
    nose = landmarks[1]
    left_eye = landmarks[33]
    right_eye = landmarks[263]
    chin = landmarks[152]
    forehead = landmarks[10]

    nx, ny = int(nose.x * w), int(nose.y * h)
    lx = int(left_eye.x * w)
    rx = int(right_eye.x * w)
    cy = int(chin.y * h)
    fy = int(forehead.y * h)

    eye_center_x = (lx + rx) // 2
    face_width = abs(rx - lx)
    dx_norm = (nx - eye_center_x) / max(face_width, 1)

    if dx_norm > 0.20:
        return "LEFT"
    elif dx_norm < -0.20:
        return "RIGHT"
    top_dist = ny - fy
    bottom_dist = cy - ny

    vertical_ratio = top_dist / max(bottom_dist, 1)

    if vertical_ratio > 1.4:
        return "DOWN"

    return "FORWARD"