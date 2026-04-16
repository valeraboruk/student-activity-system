import cv2
from backend.vision.detector import StudentDetector

def process_video(path):

    detector = StudentDetector()

    cap = cv2.VideoCapture(path)

    suspicious_frames = 0
    total_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1

        frame, suspicious = detector.analyze_frame(frame)

        if suspicious:
            suspicious_frames += 1

    cap.release()

    ratio = suspicious_frames / total_frames

    print("Suspicious ratio:", ratio)

    return ratio > 0.3