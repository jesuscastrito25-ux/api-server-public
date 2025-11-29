from fastapi import FastAPI, File, UploadFile, HTTPException
from ultralytics import YOLO
from PIL import Image
import io

API_KEY = "156sa4d65as4d56as" 

app = FastAPI()

model = YOLO("yolo11m.pt")

@app.post("/detect")
async def detect_image(key: str, image: UploadFile = File(...)):
    if key != API_KEY:
        raise HTTPException(status_code=401, detail="INVALID API KEY")

    contents = await image.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")

    result = model(img)[0]

    detections = []
    for box in result.boxes:
        detections.append({
            "class": int(box.cls),
            "label": result.names[int(box.cls)],
            "confidence": float(box.conf),
            "bbox": box.xyxy[0].tolist()
        })

    return {"predictions": detections}
