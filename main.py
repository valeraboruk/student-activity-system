from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import shutil
import os
import uuid
import cv2

from backend.vision.detector import StudentDetector  # твой детектор

app = FastAPI()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
FRONTEND_DIR = "frontend"
detector = StudentDetector()

app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")

@app.get("/")
def root():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.post("/analyze")
async def analyze_video(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1] or ".MOV"
    video_id = str(uuid.uuid4())
    video_path = os.path.join(UPLOAD_DIR, f"{video_id}{ext}")
    result_video_path = os.path.join(UPLOAD_DIR, f"{video_id}_result.mp4")
    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(result_video_path, fourcc, fps, (width, height))

    suspicious_frames = 0
    total_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame, suspicious = detector.analyze_frame(frame)
        out.write(frame)

        total_frames += 1
        if suspicious:
            suspicious_frames += 1

    cap.release()
    out.release()

    percent = (suspicious_frames / max(total_frames, 1)) * 100

    return {
        "total_frames": total_frames,
        "suspicious_frames": suspicious_frames,
        "cheating_probability": round(percent, 2),
        "saved_to": result_video_path  # Сообщаем путь к готовому видео
    }