# src/api/app.py
import io
import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import numpy as np
import cv2
import torch
from models.model import load_model
from utils import crop_faces, get_transform, LABELS

app = FastAPI(title="Face Emotion API")

MODEL_PATH = "checkpoints/best.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(MODEL_PATH, device=DEVICE)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    npimg = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse(status_code=400, content={"error":"cannot decode image"})
    crops, boxes = crop_faces(frame, device=DEVICE)
    transform = get_transform()
    faces = []
    for crop, box in zip(crops, boxes):
        x = transform(crop).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            label = LABELS[int(probs.argmax())]
        faces.append({
            "box":[int(v) for v in box],
            "label": label,
            "probs": {LABELS[i]: float(probs[i]) for i in range(len(LABELS))}
        })
    return {"faces": faces}

# health check
@app.get("/health")
def health():
    return {"status":"ok", "device": DEVICE}

if __name__ == "__main__":
    uvicorn.run("src.api.app:app", host="0.0.0.0", port=8000, reload=False)
