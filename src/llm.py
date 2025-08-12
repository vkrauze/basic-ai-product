#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Функции для работы с LLM API через OpenRouter
"""
from typing import Dict, List, Any, Optional
import os
import logging
import json
import time
from openai import OpenAI
from io import BytesIO
import base64
import httpx

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Клиент OpenAI для работы с OpenRouter
client = None

def init_llm(api_key: str, base_url: str = "https://openrouter.ai/api/v1") -> None:
    """
    Инициализирует клиент для работы с LLM через OpenRouter
    
    Args:
        api_key: API ключ OpenRouter
        base_url: Базовый URL для API (по умолчанию OpenRouter)
    """
    global client
    client = OpenAI(
        api_key=api_key,
        base_url=base_url
    )
    logger.info("LLM клиент инициализирован")

async def generate_response(
    messages: List[Dict[str, str]], 
    model: str = "qwen/qwen3-30b-a3b:free", 
    temperature: float = 0.7,
    max_tokens: int = 1000
) -> Optional[str]:
    """
    Генерирует ответ от LLM на основе сообщений
    
    Args:
        messages: Список сообщений в формате [{role, content}]
        model: Модель для использования
        temperature: Температура генерации (0.0-1.0)
        max_tokens: Максимальное количество токенов в ответе
        
    Returns:
        Текст ответа или None в случае ошибки
    """
    # Поддержка локального провайдера (Ollama)
    llm_provider = os.getenv("LLM_PROVIDER", "cloud").lower()
    if llm_provider == "local":
        try:
            ollama_model = os.getenv("LLM_LOCAL_MODEL", "llama3.1:8b-instruct")
            return _ollama_chat_text(messages, ollama_model, temperature, max_tokens)
        except Exception as e:
            logger.error(f"Ошибка локального LLM (Ollama): {e}")
            return None

    # Поддержка локального провайдера LM Studio (OpenAI-совместимый API)
    if llm_provider == "lmstudio":
        try:
            base_url = os.getenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")
            model_name = os.getenv("LLM_LMSTUDIO_MODEL") or os.getenv("LLM_LOCAL_MODEL") or "qwen2.5vl:7b"
            lm_client = OpenAI(api_key=os.getenv("LMSTUDIO_API_KEY", "lm-studio"), base_url=base_url)
            logger.info("LM Studio chat request: model=%s, messages=%d", model_name, len(messages))
            response = lm_client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            result = response.choices[0].message.content
            logger.info("LM Studio chat response: %d chars", len(result or ""))
            return result
        except Exception as e:
            logger.error("Ошибка LM Studio LLM: %s", e)
            return None

    if client is None:
        logger.error("LLM клиент не инициализирован")
        return None
    
    try:
        # Логирование запроса
        logger.info(f"Запрос к LLM: модель={model}, температура={temperature}")
        logger.debug(f"Сообщения: {json.dumps(messages, ensure_ascii=False)}")
        
        # Отправка запроса к API
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        # Получение и логирование ответа
        result = response.choices[0].message.content
        logger.info(f"Получен ответ от LLM ({len(result)} символов)")
        logger.debug(f"Ответ: {result}")
        
        return result
    except Exception as e:
        logger.error(f"Ошибка при запросе к LLM: {e}")
        return None


async def generate_vision_response(
    question: str,
    image_base64: str,
    mime_type: str = "image/jpeg",
    model: str = None,
    temperature: float = 0.3,
    max_tokens: int = 500,
) -> Optional[str]:
    """
    Генерирует ответ от LLM с учетом изображения (Vision)

    Args:
        question: Текстовый вопрос пользователя или сценарный запрос
        image_base64: Изображение, закодированное в base64 (без префикса data:)
        mime_type: MIME-тип изображения (по умолчанию image/jpeg)
        model: Имя модели Vision (по умолчанию из переменной окружения VISION_MODEL)
        temperature: Температура генерации
        max_tokens: Максимальное количество токенов в ответе

    Returns:
        Текст ответа или None в случае ошибки
    """
    # Локальный Vision через Ollama
    vision_provider = os.getenv("VISION_PROVIDER", "cloud").lower()
    if vision_provider == "local":
        try:
            ollama_model = model or os.getenv("VISION_LOCAL_MODEL", "llama3.2-11b-vision")
            return _ollama_chat_vision(
                question=question,
                image_base64=image_base64,
                model=ollama_model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as e:
            logger.error(f"Ошибка локального Vision (Ollama): {e}")
            return None

    if vision_provider == "lmstudio":
        try:
            base_url = os.getenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")
            lm_client = OpenAI(api_key=os.getenv("LMSTUDIO_API_KEY", "lm-studio"), base_url=base_url)
            vision_model = model or os.getenv("VISION_LMSTUDIO_MODEL") or os.getenv("VISION_LOCAL_MODEL") or "qwen2.5vl:7b"

            start_ts = time.monotonic()
            question_preview = (question or "").strip()
            if len(question_preview) > 120:
                question_preview = question_preview[:117] + "..."
            logger.info(
                "Vision(LM Studio) request | model=%s | temp=%.2f | mime=%s | img_b64_len=%d | question=\"%s\"",
                vision_model,
                temperature,
                mime_type,
                len(image_base64 or ""),
                question_preview,
            )

            data_url = f"data:{mime_type};base64,{image_base64}"

            try:
                from src.prompts import load_system_prompt
                base_system = load_system_prompt() or "Ты SnapSplain: отвечай кратко и по делу."
            except Exception:
                base_system = "Ты SnapSplain: отвечай кратко и по делу."
            vision_rules = (
                "Правила Vision: отвечай только по тому, что видно на фото; "
                "не выдумывай детали; если не уверен — скажи, что не уверен; "
                "сначала мысленно определи класс сцены: улица/здание/объект/блюдо; "
                "упоминай еду и кулинарию только если на фото действительно блюдо; "
                "ответ — 1–2 предложения, без списков."
            )
            system_content = f"{base_system}\n\n{vision_rules}"

            response = lm_client.chat.completions.create(
                model=vision_model,
                messages=[
                    {"role": "system", "content": system_content},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": question},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    },
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )

            result = response.choices[0].message.content
            duration_s = time.monotonic() - start_ts
            logger.info(
                "Vision(LM Studio) response | chars=%d | duration=%.2fs",
                len(result or ""),
                duration_s,
            )
            logger.debug(f"Ответ: {result}")
            return result
        except Exception as e:
            logger.error("Ошибка Vision LM Studio: %s", e)
            return None

    if client is None:
        logger.error("LLM клиент не инициализирован")
        return None

    vision_model = model or os.getenv("VISION_MODEL", "meta-llama/llama-3.2-11b-vision-instruct:free")

    try:
        start_ts = time.monotonic()
        question_preview = (question or "").strip()
        if len(question_preview) > 120:
            question_preview = question_preview[:117] + "..."
        logger.info(
            "Vision request | model=%s | temp=%.2f | mime=%s | img_b64_len=%d | question=\"%s\"",
            vision_model,
            temperature,
            mime_type,
            len(image_base64 or ""),
            question_preview,
        )

        data_url = f"data:{mime_type};base64,{image_base64}"

        # Загружаем системный промпт и добавляем правила Vision
        try:
            from src.prompts import load_system_prompt
            base_system = load_system_prompt() or "Ты SnapSplain: отвечай кратко и по делу."
        except Exception:
            base_system = "Ты SnapSplain: отвечай кратко и по делу."
        vision_rules = (
            "Правила Vision: отвечай только по тому, что видно на фото; "
            "не выдумывай детали; если не уверен — скажи, что не уверен; "
            "сначала мысленно определи класс сцены: улица/здание/объект/блюдо; "
            "упоминай еду и кулинарию только если на фото действительно блюдо; "
            "ответ — 1–2 предложения, без списков."
        )
        system_content = f"{base_system}\n\n{vision_rules}"

        response = client.chat.completions.create(
            model=vision_model,
            messages=[
                {
                    "role": "system",
                    "content": system_content,
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        result = response.choices[0].message.content
        duration_s = time.monotonic() - start_ts
        logger.info(
            "Vision response | chars=%d | duration=%.2fs",
            len(result or ""),
            duration_s,
        )
        logger.debug(f"Ответ: {result}")
        return result
    except Exception as e:
        logger.error(f"Ошибка при запросе к Vision LLM: {e}")
        return None


def _ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")


def _ollama_chat_text(
    openai_messages: List[Dict[str, str]],
    model: str,
    temperature: float,
    max_tokens: int,
) -> Optional[str]:
    url = f"{_ollama_base_url()}/api/chat"
    messages = [{"role": m.get("role", "user"), "content": m.get("content", "")} for m in openai_messages]
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    logger.info(f"Ollama chat request: model={model}, messages={len(messages)}")
    with httpx.Client(timeout=120) as client_http:
        resp = client_http.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    msg = data.get("message", {}) if isinstance(data, dict) else {}
    content = msg.get("content") or (data.get("response") if isinstance(data, dict) else None)
    if content:
        logger.info(f"Ollama chat response: {len(content)} chars")
        return content
    return None


def _ollama_chat_vision(
    question: str,
    image_base64: str,
    model: str,
    temperature: float = 0.2,
    max_tokens: int = 400,
) -> Optional[str]:
    url = f"{_ollama_base_url()}/api/chat"
    # Жесткие правила ответа для Vision локально (LLaVA и др.)
    system_rules = (
        "Отвечай строго на русском языке кириллицей. "
        "Кратко опиши, что изображено на фото — одно короткое предложение. "
        "Без списков, нумерации, маркеров, заголовков и двоеточий. "
        "Только по видимому, без домыслов."
    )
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": system_rules,
            },
            {
                "role": "user",
                "content": question,
                "images": [image_base64],
            },
        ],
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }
    logger.info(
        "Ollama vision request: model=%s, img_b64_len=%d, temp=%.2f, max_tokens=%d",
        model,
        len(image_base64),
        temperature,
        max_tokens,
    )
    with httpx.Client(timeout=180) as client_http:
        resp = client_http.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    msg = data.get("message", {}) if isinstance(data, dict) else {}
    content = msg.get("content") or (data.get("response") if isinstance(data, dict) else None)
    if content:
        logger.info(f"Ollama vision response: {len(content)} chars")
        return content
    return None


async def transcribe_audio(
    audio_bytes: bytes,
    mime_type: str = "audio/ogg",
    filename: str = "audio.ogg",
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Optional[str]:
    """
    Транскрибирует аудио в текст с использованием облачного ASR (Groq/OpenAI).

    Args:
        audio_bytes: Сырые байты аудиофайла
        mime_type: MIME-тип аудио
        filename: Имя файла для передачи SDK
        provider: Провайдер ASR (groq|openai). По умолчанию из ASR_PROVIDER
        model: Имя модели. По умолчанию из ASR_MODEL

    Returns:
        Распознанный текст или None в случае ошибки
    """
    asr_provider = (provider or os.getenv("ASR_PROVIDER", "groq")).lower()
    # Выбираем модель по провайдеру, игнорируя пустые значения в .env
    if asr_provider == "local":
        asr_model = model or os.getenv("ASR_LOCAL_MODEL") or "small"
    elif asr_provider == "groq":
        asr_model = model or os.getenv("ASR_MODEL") or "whisper-large-v3"
    elif asr_provider == "openai":
        asr_model = model or os.getenv("ASR_MODEL") or "whisper-1"
    else:
        asr_model = model or os.getenv("ASR_MODEL") or "whisper-1"

    try:
        if asr_provider == "local":
            # Локальная транскрибация с помощью faster-whisper
            try:
                import tempfile
                from faster_whisper import WhisperModel  # type: ignore
            except Exception as e:
                logger.error("faster-whisper не установлен: %s", e)
                logger.error("Установите: pip install faster-whisper и ffmpeg в систему")
                return None

            device = os.getenv("ASR_LOCAL_DEVICE", "cpu")
            compute_type = os.getenv("ASR_LOCAL_COMPUTE", "int8")

            # Сохраняем во временный файл (faster-whisper ожидает путь)
            with tempfile.NamedTemporaryFile(suffix=filename.split('.')[-1].join(['.', '']), delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            try:
                logger.info("ASR(local) запуск: model=%s device=%s compute=%s", asr_model, device, compute_type)
                wmodel = WhisperModel(asr_model, device=device, compute_type=compute_type)
                segments, info = wmodel.transcribe(tmp_path, beam_size=1)
                text_parts = [seg.text for seg in segments]
                text = " ".join(p.strip() for p in text_parts if p and p.strip())
                if not text:
                    logger.error("ASR(local) вернул пустой результат")
                    return None
                logger.info("ASR(local) распознал %d символов", len(text))
                return text
            except Exception as e:
                logger.error("Ошибка ASR(local): %s", e)
                return None
            finally:
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

        elif asr_provider == "groq":
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                logger.error("GROQ_API_KEY не задан для ASR_PROVIDER=groq")
                return None
            # Некоторые конфигурации требуют завершающий слэш в base_url
            asr_client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1/")
        elif asr_provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                logger.error("OPENAI_API_KEY не задан для ASR_PROVIDER=openai")
                return None
            asr_client = OpenAI(api_key=api_key)
        else:
            logger.error(f"Неизвестный ASR_PROVIDER: {asr_provider}")
            return None

        buffer = BytesIO(audio_bytes)
        buffer.name = filename

        logger.info(f"ASR запрос: provider={asr_provider}, model={asr_model}, mime={mime_type}")
        result = asr_client.audio.transcriptions.create(
            model=asr_model,
            file=buffer,
        )

        text = getattr(result, "text", None) or (result.get("text") if isinstance(result, dict) else None)
        if not text:
            logger.error("ASR вернул пустой результат")
            return None
        logger.info(f"ASR распознал {len(text)} символов")
        return text
    except Exception as e:
        logger.error(f"Ошибка при ASR-транскрибации: {e}")
        return None