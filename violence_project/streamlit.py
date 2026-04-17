import os
import tempfile
import cv2
import numpy as np
import torch
import streamlit as st
from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
NUM_FRAMES = 16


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


@st.cache_resource
def load_model_and_processor():
    if not os.path.exists(MODEL_DIR):
        raise FileNotFoundError(f"Не найдена папка модели: {MODEL_DIR}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaded_processor = VideoMAEImageProcessor.from_pretrained(MODEL_DIR)
    loaded_model = VideoMAEForVideoClassification.from_pretrained(MODEL_DIR)

    loaded_model.to(device)
    loaded_model.eval()

    loaded_id2label = loaded_model.config.id2label

    debug_info = {
        "device": str(device),
        "model_dir": MODEL_DIR,
        "num_labels": loaded_model.config.num_labels,
        "id2label": loaded_id2label,
    }

    return loaded_model, loaded_processor, loaded_id2label, device, debug_info


def predict_video(model, processor, video_path, device, num_frames=16):
    clip = read_video_clip(video_path, num_frames=num_frames)

    if clip is None:
        raise ValueError("Не удалось прочитать видео или извлечь кадры.")

    inputs = processor(list(clip), return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)

    with torch.no_grad():
        outputs = model(pixel_values=pixel_values)
        probs = torch.softmax(outputs.logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())

    return {
        "pred_idx": pred_idx,
        "confidence": confidence,
        "probs": probs.cpu().numpy().tolist(),
    }


st.set_page_config(page_title="Violence Video Classifier", layout="centered")

st.title("Violence Video Classifier")
st.write("Загрузка видео и классификация: Violence / NonViolence")

with st.spinner("Загрузка модели..."):
    model, processor, id2label, device, debug_info = load_model_and_processor()

st.success(f"Модель загружена. Device: {debug_info['device']}")

with st.expander("Диагностика модели"):
    st.write("Model dir:", debug_info["model_dir"])
    st.write("Num labels:", debug_info["num_labels"])
    st.write("id2label:", debug_info["id2label"])

uploaded_file = st.file_uploader(
    "Загрузи видео",
    type=["mp4", "avi", "mov", "mkv"]
)

if uploaded_file is not None:
    suffix = os.path.splitext(uploaded_file.name)[1]

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_video_path = tmp_file.name

    st.video(temp_video_path)

    if st.button("Сделать предсказание"):
        try:
            with st.spinner("Анализ видео..."):
                result = predict_video(
                    model=model,
                    processor=processor,
                    video_path=temp_video_path,
                    device=device,
                    num_frames=NUM_FRAMES,
                )

            pred_idx = result["pred_idx"]
            confidence = result["confidence"]
            probs = result["probs"]

            predicted_label = id2label[pred_idx]

            st.subheader("Результат")
            st.write(f"**Предсказание:** {predicted_label}")
            st.write(f"**Confidence:** {confidence:.4f}")

            st.subheader("Вероятности")
            st.write({
                "NonViolence": round(float(probs[0]), 4),
                "Violence": round(float(probs[1]), 4),
            })

            if predicted_label == "Violence":
                st.error("Обнаружен класс: Violence")
            else:
                st.success("Обнаружен класс: NonViolence")

        except Exception as e:
            st.exception(e)

        finally:
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)