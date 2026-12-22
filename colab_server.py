# -*- coding: utf-8 -*-
"""
Бузя RWKV-7 API для Google Colab.
Запускается из Buzya_Colab.ipynb. Модель и база хранятся на Google Drive.
"""

import os
os.environ["RWKV_V7_ON"] = "1"
os.environ["RWKV_JIT_ON"] = "0"
os.environ["RWKV_CUDA_ON"] = "0"

import json
import threading
from pathlib import Path

import torch
import gradio as gr
from google.colab import drive
from rwkv.model import RWKV
from rwkv.utils import PIPELINE

# Google Drive
if not os.path.isdir("/content/drive/MyDrive"):
    drive.mount("/content/drive")

WORK_DIR = Path("/content/drive/MyDrive/Buzya-RWKV")
WORK_DIR.mkdir(parents=True, exist_ok=True)

# RWKV loader expects the model path WITHOUT the .pth suffix.
MODEL_BASE = WORK_DIR / "Buzya-RWKV7-2.9B"
MODEL_FILE = Path(str(MODEL_BASE) + ".pth")
DATA_FILE = WORK_DIR / "buzya_data.json"

if not MODEL_FILE.is_file():
    raise FileNotFoundError(
        "Не найдена модель: " + str(MODEL_FILE) +
        "\nПоложи Buzya-RWKV7-2.9B.pth в MyDrive/Buzya-RWKV."
    )

MODEL = None
PIPE = None
MODEL_LOCK = threading.Lock()
DATA_LOCK = threading.Lock()

def load_database():
    if DATA_FILE.exists():
        try:
            with open(DATA_FILE, "r", encoding="utf-8") as file:
                data = json.load(file)

            if isinstance(data, dict):
                # Migration from the earlier Colab prototype:
                # old chats were stored as a dict and memory as one string.
                data.setdefault("chats", [])
                old_chats = data.get("chats", [])
                if isinstance(old_chats, dict):
                    converted = []
                    for index, (chat_id, old_chat) in enumerate(old_chats.items()):
                        if not isinstance(old_chat, dict):
                            continue
                        converted.append({
                            "id": str(chat_id),
                            "ts": index + 1,
                            "title": old_chat.get("title", "Без названия"),
                            "messages": old_chat.get("messages", []),
                            "trust": old_chat.get("trust", 65)
                        })
                    data["chats"] = converted
                elif not isinstance(old_chats, list):
                    data["chats"] = []

                old_memory = data.get("memory", [])
                if isinstance(old_memory, str):
                    data["memory"] = [
                        line.strip().lstrip("-• ").strip()
                        for line in old_memory.splitlines()
                        if line.strip()
                    ]
                elif not isinstance(old_memory, list):
                    data["memory"] = []

                data.setdefault("curId", None)
                data.setdefault("cfg", {})
                if data["chats"] and not data.get("curId"):
                    data["curId"] = data["chats"][-1].get("id")
                return data

        except Exception as error:
            print("Не удалось прочитать базу:", error)

    return {"chats": [], "curId": None, "memory": [], "cfg": {}}

def save_database():
    with DATA_LOCK:
        temporary = DATA_FILE.with_suffix(".tmp")
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(DB, file, ensure_ascii=False, indent=2)
        temporary.replace(DATA_FILE)

def load_model():
    global MODEL, PIPE
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        strategy = "cuda fp16"
    else:
        print("GPU не найдена. Использую cpu fp32i8.")
        strategy = "cpu fp32i8"

    MODEL = RWKV(model=str(MODEL_BASE), strategy=strategy)
    PIPE = PIPELINE(MODEL, "rwkv_vocab_v20230424")
    print("Бузя загружена.")

def make_prompt(messages):
    parts = []
    for item in messages[-24:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role", "user")
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            parts.append("Инструкция для Бузи:\n" + content)
        elif role == "assistant":
            parts.append("Бузя: " + content)
        else:
            parts.append("Собеседник: " + content)
    parts.append("Бузя:")
    return "\n".join(parts)

def generate(prompt, max_tokens=260):
    if MODEL is None or PIPE is None:
        raise RuntimeError("Модель ещё не загружена.")

    with MODEL_LOCK:
        tokens = PIPE.encode(prompt)
        output, state = MODEL.forward(tokens, None)
        generated = []
        answer = ""

        for _ in range(max_tokens):
            token = PIPE.sample_logits(
                output,
                temperature=0.72,
                top_p=0.86
            )
            if token == 0:
                break

            generated.append(token)
            decoded = PIPE.decode(generated)

            stop_at = None
            for marker in ("\nСобеседник:", "\nПользователь:", "\nБузя:"):
                position = decoded.find(marker)
                if position >= 0:
                    stop_at = position
                    break

            if stop_at is not None:
                answer = decoded[:stop_at]
                break

            answer = decoded
            output, state = MODEL.forward([token], state)

    return answer.strip()

def chat(messages):
    if not isinstance(messages, list):
        raise ValueError("Ожидался список сообщений.")
    prompt = make_prompt(messages)
    reply = generate(prompt)
    return reply or "Я немного задумалась -_- Попробуй ещё раз."

def load_state():
    return DB

def save_state(payload):
    if not isinstance(payload, dict):
        raise ValueError("Ожидался объект состояния.")
    DB["chats"] = payload.get("chats", [])
    DB["curId"] = payload.get("curId")
    DB["memory"] = payload.get("memory", [])
    DB["cfg"] = payload.get("cfg", {})
    DB["updatedAt"] = payload.get("updatedAt")
    save_database()
    return "Состояние сохранено на Google Диск."

print("Загружаю модель...")
load_model()

# Эти события используются веб-оболочкой через Gradio API.
with gr.Blocks(title="Бузя RWKV API") as demo:
    gr.Markdown("## Бузя RWKV API\nСервер модели запущен. Эту страницу можно оставить открытой.")
    
    messages_input = gr.JSON(visible=False)
    answer_output = gr.Textbox(visible=False)
    chat_button = gr.Button("chat", visible=False)
    chat_button.click(
        fn=chat,
        inputs=messages_input,
        outputs=answer_output,
        api_name="chat"
    )

    state_input = gr.JSON(visible=False)
    save_output = gr.Textbox(visible=False)
    save_button = gr.Button("save_state", visible=False)
    save_button.click(
        fn=save_state,
        inputs=state_input,
        outputs=save_output,
        api_name="save_state"
    )

    state_output = gr.JSON(visible=False)
    load_button = gr.Button("load_state", visible=False)
    load_button.click(
        fn=load_state,
        inputs=[],
        outputs=state_output,
        api_name="load_state"
    )

demo.queue().launch(
    share=True,
    show_error=True,
    server_name="0.0.0.0"
)
