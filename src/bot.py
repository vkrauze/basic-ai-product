#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Функции для работы с Telegram API
"""
from typing import Dict, Any
import logging
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
import os
from pathlib import Path
from io import BytesIO

from src.llm import generate_response, generate_vision_response
from src.scenarios import build_vision_question
from src.prompts import create_messages_for_llm
from src.memory import add_message, clear_dialog_history
from src.scenarios import handle_start_command, handle_service_inquiry, detect_service_type

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Инициализация бота и диспетчера
bot = None
dp = None

async def init_bot(token: str) -> None:
    """
    Инициализирует бота с указанным токеном
    """
    global bot, dp
    bot = Bot(token=token)
    dp = Dispatcher()
    
    # Регистрация обработчиков (минимальный набор для совместимости с тестами)
    dp.message.register(cmd_start, Command("start"))
    dp.message.register(echo)
    
    logger.info("Бот инициализирован")

async def cmd_start(message: types.Message) -> None:
    """
    Обработчик команды /start
    """
    user_id = message.from_user.id
    chat_id = message.chat.id
    logger.info(f"Пользователь {user_id} запустил бота")
    
    # Используем сценарий приветствия
    await handle_start_command(message)

async def echo(message: types.Message) -> None:
    """
    Обработчик входящих сообщений: текст и фото
    """
    user_id = message.from_user.id
    chat_id = message.chat.id
    
    # Обработка фото
    if getattr(message, "photo", None):
        await handle_photo(message)
        return
    
    user_text = message.text or ""
    
    logger.info(f"Пользователь {user_id} отправил сообщение: {user_text}")
    
    # Отправляем индикатор набора текста
    await bot.send_chat_action(chat_id=chat_id, action="typing")
    
    # Определяем, интересуется ли пользователь конкретной услугой
    service_type = detect_service_type(user_text)
    
    if service_type:
        # Если определили тип услуги, используем специальный сценарий
        logger.info(f"Определен тип услуги: {service_type}")
        await handle_service_inquiry(message, service_type)
    else:
        # Если тип услуги не определен, обрабатываем как обычный запрос
        # Сохраняем сообщение пользователя в историю
        add_message(chat_id, "user", user_text)
        
        # Создаем сообщения для LLM (без передачи chat_id для совместимости с тестами)
        messages = create_messages_for_llm(user_text)
        
        # Получаем ответ от LLM
        response = await generate_response(messages)
        
        if response:
            # Добавляем кликабельные ссылки в ответ
            from src.scenarios import add_clickable_links
            formatted_response = add_clickable_links(response)
            
            # Отправляем ответ пользователю с поддержкой HTML-форматирования
            await message.answer(formatted_response, parse_mode="HTML")
            logger.info(f"Отправлен ответ LLM пользователю {user_id}")
            
            # Сохраняем оригинальный ответ ассистента в историю
            add_message(chat_id, "assistant", response)
        else:
            # В случае ошибки отправляем стандартный ответ с кликабельной ссылкой
            from aiogram.utils.markdown import hlink
            contact_link = hlink("обратитесь к менеджеру", "https://t.me/manager_technoservice")
            error_message = f"Извините, произошла ошибка. Попробуйте позже или {contact_link}."
            await message.answer(error_message, parse_mode="HTML")
            
            # Сохраняем стандартный ответ в историю (без HTML-тегов)
            add_message(chat_id, "assistant", "Извините, произошла ошибка. Попробуйте позже или обратитесь к менеджеру.")
            
            logger.error(f"Ошибка при получении ответа от LLM для пользователя {user_id}")

# Удалены команды и функциональность смены «стилей» общения

async def start_polling() -> None:
    """
    Запускает бота в режиме polling
    """
    if bot is None or dp is None:
        raise RuntimeError("Бот не инициализирован. Вызовите init_bot() сначала.")
    
    logger.info("Запуск бота в режиме polling")
    await dp.start_polling(bot)


async def handle_photo(message: types.Message) -> None:
    """
    Обработчик фотографий: принимает фото, вызывает Vision LLM и отвечает кратким описанием.
    """
    chat_id = message.chat.id
    user_id = message.from_user.id

    try:
        # Берем фото максимального размера
        photo = message.photo[-1]
        file = await bot.get_file(photo.file_id)

        # Скачиваем байты (aiogram v3)
        buffer = BytesIO()
        await bot.download(file, destination=buffer)
        image_bytes = buffer.getvalue()

        # Кодируем в base64
        import base64
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")

        # Сохраняем фото на диск
        media_dir = os.getenv("MEDIA_DIR", "media")
        Path(media_dir).mkdir(parents=True, exist_ok=True)
        # Определяем расширение по пути файла Telegram
        ext = Path(file.file_path).suffix or ".jpg"
        filename = f"{photo.file_id}{ext}"
        save_path = Path(media_dir) / filename
        with open(save_path, "wb") as f:
            f.write(image_bytes)

        # Вопрос для Vision на основе подписей/сценариев
        caption = message.caption or ""
        question = build_vision_question(caption)

        await bot.send_chat_action(chat_id=chat_id, action="typing")
        vision_answer = await generate_vision_response(
            question=question,
            image_base64=image_b64,
            mime_type="image/jpeg",
        )

        if not vision_answer:
            await message.answer("Не удалось распознать изображение. Попробуйте другое фото.")
            return

        # Отправляем ответ
        await message.answer(vision_answer, parse_mode="HTML")
        logger.info(f"Отправлен Vision-ответ пользователю {user_id}")

    except Exception as e:
        logger.error(f"Ошибка обработки фото: {e}")
        await message.answer("Произошла ошибка при обработке фото. Попробуйте позже.")