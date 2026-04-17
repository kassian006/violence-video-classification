# 🎥 Классификация видео: Violence / NonViolence

## 📌 Описание проекта

Проект реализует модель глубокого обучения для определения наличия насилия в видео.

Классы:

* **Violence** — сцены насилия
* **NonViolence** — обычные сцены

Датасет:
https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset

---

## 🧠 Модель

* Архитектура: **VideoMAE**
* Предобученная модель: `MCG-NJU/videomae-base-finetuned-kinetics`
* Фреймворк: PyTorch + HuggingFace Transformers
* Формат весов: `.safetensors`

---

## 📊 Результаты

На validation выборке:

* Accuracy: **97%+**
* Precision: **95%+**
* Recall: **98%**
* F1: **97%+**

⚠️ Замечание:
Метрики могут быть завышены из-за простоты датасета и ограниченного разнообразия сцен.

---

## 📂 Структура проекта

```
model/                      # обученная модель (config + weights)
train_videomae_rlvs.ipynb  # обучение и валидация
main.py                    # FastAPI API
streamlit.py               # веб-интерфейс
requirements.txt
```

---

## 🚀 Запуск

### 1. Установка зависимостей

```bash
pip install -r requirements.txt
```

---

### 2. Запуск API

```bash
uvicorn main:violence_app --reload --port 8002
```

Swagger:
http://127.0.0.1:8002/docs

---

### 3. Запуск интерфейса

```bash
streamlit run streamlit.py
```

---

## 🎥 Принцип работы

1. Видео разбивается на 16 кадров
2. Кадры подаются в модель VideoMAE
3. Модель возвращает вероятности классов
4. Выбирается класс с максимальной вероятностью

---

## ⚠️ Ограничения

* Модель не понимает контекст (игра, кино, реальное насилие)
* Возможны ошибки на сложных или нестандартных сценах
* Не готова к production без доработки

---

## 📌 Дальнейшее развитие

* Детекция объектов (YOLO)
* Анализ длинных видео
* Расширение датасета
* Деплой (Docker / cloud)

---

## 👤 Автор

Проект выполнен в рамках практики по deep learning.
