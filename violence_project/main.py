import os
import shutil
import uvicorn
import cv2
import numpy as np
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
NUM_FRAMES = 16

os.makedirs(UPLOADS_DIR, exist_ok=True)

violence_app = FastAPI(
    title="Violence Video Classification API",
    version="1.0.0",
    description="API for Violence / NonViolence video classification",
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = None
processor = None
id2label = None
model_debug_info = None


def read_video_clip(video_path: str, num_frames: int = 16):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return None

    if total_frames < num_frames:
        indices = list(range(total_frames))
        while len(indices) < num_frames:
            indices.append(total_frames - 1)
    else:
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()

    frames = []

    try:
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()

            if not ret or frame is None:
                continue

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    except Exception:
        cap.release()
        return None

    cap.release()

    if len(frames) == 0:
        return None

    while len(frames) < num_frames:
        frames.append(frames[-1])

    try:
        return np.stack(frames)
    except Exception:
        return None


def load_model_and_processor(model_dir: str, device: torch.device):
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"Не найдена папка модели: {model_dir}")

    loaded_processor = VideoMAEImageProcessor.from_pretrained(model_dir)
    loaded_model = VideoMAEForVideoClassification.from_pretrained(model_dir)

    loaded_model.to(device)
    loaded_model.eval()

    loaded_id2label = loaded_model.config.id2label

    debug_info = {
        "device": str(device),
        "model_dir": model_dir,
        "num_labels": loaded_model.config.num_labels,
        "id2label": loaded_id2label,
    }

    return loaded_model, loaded_processor, loaded_id2label, debug_info


def predict_video(
    loaded_model: VideoMAEForVideoClassification,
    loaded_processor: VideoMAEImageProcessor,
    video_path: str,
    device: torch.device,
    num_frames: int = 16,
):
    clip = read_video_clip(video_path, num_frames=num_frames)

    if clip is None:
        raise ValueError(f"Не удалось прочитать видео: {video_path}")

    inputs = loaded_processor(list(clip), return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)

    with torch.no_grad():
        outputs = loaded_model(pixel_values=pixel_values)
        probs = torch.softmax(outputs.logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())

    return {
        "pred_idx": pred_idx,
        "confidence": confidence,
        "probabilities": {
            "NonViolence": float(probs[0].item()),
            "Violence": float(probs[1].item()),
        },
    }


@violence_app.on_event("startup")
def startup_event():
    global model, processor, id2label, model_debug_info
    model, processor, id2label, model_debug_info = load_model_and_processor(
        MODEL_DIR,
        device,
    )


@violence_app.get("/")
def root():
    return {
        "message": "Violence Video Classification API is running",
        "device": str(device),
        "model_debug": model_debug_info,
    }


@violence_app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(device),
        "model_loaded": model is not None and processor is not None and id2label is not None,
        "model_debug": model_debug_info,
    }


@violence_app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None or processor is None or id2label is None:
        raise HTTPException(status_code=500, detail="Модель не загружена")

    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv"}
    ext = os.path.splitext(file.filename or "")[1].lower()

    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Неподдерживаемый формат файла. Разрешены: {sorted(allowed_extensions)}",
        )

    safe_name = os.path.basename(file.filename or "uploaded_video.mp4")
    temp_path = os.path.join(UPLOADS_DIR, safe_name)

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = predict_video(
            loaded_model=model,
            loaded_processor=processor,
            video_path=temp_path,
            device=device,
            num_frames=NUM_FRAMES,
        )

        pred_idx = result["pred_idx"]
        predicted_label = id2label[pred_idx]

        return JSONResponse(
            content={
                "filename": safe_name,
                "predicted_label": predicted_label,
                "confidence": round(result["confidence"], 4),
                "probabilities": {
                    "NonViolence": round(result["probabilities"]["NonViolence"], 4),
                    "Violence": round(result["probabilities"]["Violence"], 4),
                },
                "device": str(device),
                "model_debug": model_debug_info,
            }
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка обработки видео: {str(e)}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == '__main__':
    uvicorn.run(violence_app, host='127.0.0.1', port=8002)