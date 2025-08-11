#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Функции для работы с памятью диалогов
"""
from typing import Dict, List, Any, Optional, Set
import logging
import datetime
import os

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Глобальный словарь для хранения диалогов
# Ключ - идентификатор чата (chat_id), значение - список сообщений
dialogs = {}

# Множество для отслеживания чатов, где уже было первое сообщение от бота
first_bot_message_sent: Set[int] = set()

# Последнее фото по чату для связывания с последующим вопросом
last_photo_by_chat: Dict[int, Dict[str, Any]] = {}

# Последний ожидающийся текстовый вопрос для следующего фото
pending_question_by_chat: Dict[int, Dict[str, Any]] = {}

def add_message(chat_id: int, role: str, content: str) -> None:
    """
    Добавляет сообщение в историю диалога
    
    Args:
        chat_id: Идентификатор чата
        role: Роль отправителя (system/user/assistant)
        content: Текст сообщения
    """
    # Создаем запись для чата, если её еще нет
    if chat_id not in dialogs:
        dialogs[chat_id] = []
    
    # Добавляем сообщение с текущим временем
    timestamp = datetime.datetime.now().isoformat()
    message = {
        "role": role,
        "content": content,
        "timestamp": timestamp
    }
    
    dialogs[chat_id].append(message)
    logger.debug(f"Добавлено сообщение для чата {chat_id}: {role}")
    
    # Отмечаем, что для этого чата было отправлено сообщение от бота
    if role == "assistant" and chat_id not in first_bot_message_sent:
        first_bot_message_sent.add(chat_id)
        logger.info(f"Отмечено первое сообщение от бота для чата {chat_id}")

def get_dialog_history(chat_id: int, max_messages: int = 10) -> List[Dict[str, Any]]:
    """
    Возвращает историю диалога для указанного чата
    
    Args:
        chat_id: Идентификатор чата
        max_messages: Максимальное количество последних сообщений для возврата
        
    Returns:
        Список сообщений в формате [{role, content, timestamp}]
    """
    if chat_id not in dialogs:
        logger.debug(f"История для чата {chat_id} не найдена")
        return []
    
    # Возвращаем последние max_messages сообщений
    history = dialogs[chat_id][-max_messages:] if len(dialogs[chat_id]) > max_messages else dialogs[chat_id]
    logger.debug(f"Получена история для чата {chat_id}: {len(history)} сообщений")
    return history

def get_dialog_messages_for_llm(chat_id: int, max_messages: int = 10) -> List[Dict[str, str]]:
    """
    Возвращает историю диалога в формате для отправки в LLM API
    
    Args:
        chat_id: Идентификатор чата
        max_messages: Максимальное количество последних сообщений
        
    Returns:
        Список сообщений в формате [{role, content}] без timestamp
    """
    history = get_dialog_history(chat_id, max_messages)
    
    # Преобразуем в формат для LLM (без timestamp)
    llm_messages = []
    for message in history:
        if message["role"] in ["system", "user", "assistant"]:
            llm_messages.append({
                "role": message["role"],
                "content": message["content"]
            })
    
    return llm_messages

def clear_dialog_history(chat_id: int) -> None:
    """
    Очищает историю диалога для указанного чата
    
    Args:
        chat_id: Идентификатор чата
    """
    if chat_id in dialogs:
        dialogs[chat_id] = []
        logger.info(f"История диалога для чата {chat_id} очищена")
    
    # Также удаляем информацию о первом сообщении
    if chat_id in first_bot_message_sent:
        first_bot_message_sent.remove(chat_id)
        logger.info(f"Сброшена информация о первом сообщении для чата {chat_id}")

def is_first_bot_message(chat_id: int) -> bool:
    """
    Проверяет, было ли уже отправлено первое сообщение от бота для данного чата
    
    Args:
        chat_id: Идентификатор чата
        
    Returns:
        True, если это первое сообщение от бота, иначе False
    """
    return chat_id not in first_bot_message_sent

def set_last_photo(chat_id: int, image_base64: str, mime_type: str, path: str) -> None:
    """
    Сохраняет информацию о последнем фото для чата (для последующего текстового вопроса).
    """
    # Удаляем предыдущее сохраненное фото этого чата, если оно существует и отличается
    previous = last_photo_by_chat.get(chat_id)
    if previous:
        prev_path = previous.get("path")
        if prev_path and prev_path != path and os.path.isfile(prev_path):
            try:
                os.remove(prev_path)
                logger.info(f"Удалено предыдущее фото для чата {chat_id}: {prev_path}")
            except Exception as e:
                logger.warning(f"Не удалось удалить предыдущее фото {prev_path}: {e}")

    last_photo_by_chat[chat_id] = {
        "image_base64": image_base64,
        "mime_type": mime_type,
        "path": path,
        "timestamp": datetime.datetime.now().timestamp(),
    }
    logger.info(f"Сохранено последнее фото для чата {chat_id}: {path}")

def get_last_photo(chat_id: int, max_age_seconds: int = 300) -> Optional[Dict[str, Any]]:
    """
    Возвращает сведения о последнем фото, если оно не старше max_age_seconds.
    """
    info = last_photo_by_chat.get(chat_id)
    if not info:
        return None
    ts = info.get("timestamp", 0)
    age_ok = (datetime.datetime.now().timestamp() - ts) <= max_age_seconds
    return info if age_ok else None

def clear_last_photo(chat_id: int) -> None:
    """
    Очищает сохраненное последнее фото для чата.
    """
    if chat_id in last_photo_by_chat:
        info = last_photo_by_chat.get(chat_id)
        path = info.get("path") if info else None
        if path and os.path.isfile(path):
            try:
                os.remove(path)
                logger.info(f"Удалено сохраненное фото при очистке для чата {chat_id}: {path}")
            except Exception as e:
                logger.warning(f"Не удалось удалить файл {path} при очистке: {e}")
        last_photo_by_chat.pop(chat_id, None)
        logger.info(f"Очищено последнее фото для чата {chat_id}")

def set_pending_question(chat_id: int, question_text: str) -> None:
    """
    Сохраняет последний текстовый вопрос пользователя для использования с ближайшим фото.
    """
    pending_question_by_chat[chat_id] = {
        "text": question_text,
        "timestamp": datetime.datetime.now().timestamp(),
    }
    logger.debug(f"Сохранен ожидающийся вопрос для чата {chat_id}")

def get_pending_question(chat_id: int, max_age_seconds: int = 300) -> Optional[str]:
    """
    Возвращает ожидающийся вопрос, если он не старше max_age_seconds.
    """
    info = pending_question_by_chat.get(chat_id)
    if not info:
        return None
    ts = info.get("timestamp", 0)
    if (datetime.datetime.now().timestamp() - ts) <= max_age_seconds:
        return info.get("text") or None
    return None

def clear_pending_question(chat_id: int) -> None:
    """
    Очищает сохраненный ожидающийся вопрос.
    """
    if chat_id in pending_question_by_chat:
        pending_question_by_chat.pop(chat_id, None)
        logger.debug(f"Очищен ожидающийся вопрос для чата {chat_id}")