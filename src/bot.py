#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Функции для работы с Telegram API
"""
from typing import Dict, Any
import logging
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.types import BotCommand
import os
from pathlib import Path
from io import BytesIO

from src.llm import generate_response, generate_vision_response, transcribe_audio
from src.scenarios import build_vision_question
from src.prompts import create_messages_for_llm
from src.memory import (
    add_message,
    clear_dialog_history,
    set_last_photo,
    get_last_photo,
    clear_last_photo,
    set_pending_question,
    get_pending_question,
    clear_pending_question,
    get_dialog_history,
    init_journal,
    save_entry,
    list_entries,
    get_entry_media,
)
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
    dp.message.register(cmd_help, Command("help"))
    dp.message.register(cmd_save, Command("save"))
    dp.message.register(cmd_journal, Command("journal"))
    dp.message.register(cmd_clear_journal, Command("clear_journal"))
    dp.message.register(echo)
    
    logger.info("Бот инициализирован")

    # Устанавливаем список команд в меню Telegram
    await bot.set_my_commands([
        BotCommand(command="start", description="Запустить бота"),
        BotCommand(command="help", description="Список команд"),
        BotCommand(command="save", description="Сохранить в журнал"),
        BotCommand(command="journal", description="Показать журнал (/journal [page])"),
        BotCommand(command="clear_journal", description="Очистить журнал (только текущий чат)"),
    ])

async def cmd_start(message: types.Message) -> None:
    """
    Обработчик команды /start
    """
    user_id = message.from_user.id
    chat_id = message.chat.id
    logger.info(f"Пользователь {user_id} запустил бота")
    
    # Используем сценарий приветствия
    await handle_start_command(message)
    
    # Подсказка по журналу
    await message.answer("Журнал активен: используйте /save для сохранения текущего ответа и /journal для просмотра.")


async def cmd_help(message: types.Message) -> None:
    """
    Печатает список поддерживаемых команд.
    """
    text = (
        "/start — запустить бота\n"
        "/help — список команд\n"
        "/save — сохранить последнюю пару вопрос/ответ (и фото) в журнал\n"
        "/journal [page] — показать журнал\n"
        "/clear_journal — очистить журнал для этого чата"
    )
    await message.answer(text)


async def cmd_clear_journal(message: types.Message) -> None:
    """
    Очищает журнал для текущего чата.
    """
    chat_id = message.chat.id
    try:
        from src.memory import clear_journal
        removed = clear_journal(chat_id)
        await message.answer(f"Удалено записей: {removed}")
    except Exception as e:
        logger.error(f"Ошибка очистки журнала: {e}")
        await message.answer("Не удалось очистить журнал.")

async def echo(message: types.Message) -> None:
    """
    Обработчик входящих сообщений: текст и фото
    """
    user_id = message.from_user.id
    chat_id = message.chat.id
    
    # Обработка голосовых
    if getattr(message, "voice", None):
        await handle_voice(message)
        return

    # Обработка фото
    if getattr(message, "photo", None):
        await handle_photo(message)
        return

    # Обработка изображений, отправленных как файл (document)
    if getattr(message, "document", None) and getattr(message.document, "mime_type", "").startswith("image/"):
        await handle_image_document(message)
        return
    
    user_text = message.text or ""
    
    logger.info(f"Пользователь {user_id} отправил сообщение: {user_text}")

    # Если недавно было фото — используем его вместе с вопросом
    last_photo = get_last_photo(chat_id)
    if last_photo and user_text.strip():
        await bot.send_chat_action(chat_id=chat_id, action="typing")
        vision_answer = await generate_vision_response(
            question=user_text.strip(),
            image_base64=last_photo.get("image_base64", ""),
            mime_type=last_photo.get("mime_type", "image/jpeg"),
        )
        if vision_answer:
            from src.scenarios import add_clickable_links
            formatted = add_clickable_links(vision_answer)
            await message.answer(formatted, parse_mode="HTML")
            add_message(chat_id, "user", user_text)
            add_message(chat_id, "assistant", vision_answer)
            clear_last_photo(chat_id)
            return

    # Если пользователь заранее сообщил, что пришлет фото — запоминаем вопрос
    if user_text.strip():
        set_pending_question(chat_id, user_text.strip())
    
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
        
        # Создаем сообщения для LLM с учетом истории чата
        messages = create_messages_for_llm(user_text, chat_id)
        
        # Получаем ответ от LLM
        response = await generate_response(messages, temperature=0.3)
        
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
        logger.info(f"Фото сохранено: {save_path}")

        # Запоминаем фото для возможного последующего текстового вопроса
        set_last_photo(chat_id, image_b64, "image/jpeg", str(save_path))

        # Вопрос: либо из pending_question, либо из подписи, либо общий
        pending = get_pending_question(chat_id)
        caption = message.caption or ""
        if pending:
            question = pending
        else:
            question = build_vision_question(caption)

        # Сохраняем вопрос в историю диалога
        add_message(chat_id, "user", question)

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

        # Сбрасываем pending вопрос (если был)
        clear_pending_question(chat_id)

        # Сохраняем ответ ассистента в историю
        add_message(chat_id, "assistant", vision_answer)

    except Exception as e:
        logger.error(f"Ошибка обработки фото: {e}")
        await message.answer("Произошла ошибка при обработке фото. Попробуйте позже.")


async def cmd_save(message: types.Message) -> None:
    """
    Сохраняет последнюю пару вопрос/ответ и фото (если есть) в журнал.
    """
    chat_id = message.chat.id
    last = get_last_photo(chat_id)
    # Берём последние тексты из оперативной памяти диалога
    history = get_dialog_history(chat_id, max_messages=2)
    question = None
    answer = None
    for msg in reversed(history):
        if msg["role"] == "assistant" and answer is None:
            answer = msg["content"]
        elif msg["role"] == "user" and question is None:
            question = msg["content"]
    media_path = last.get("path") if last else None
    try:
        entry_id = save_entry(chat_id, question, answer, media_path=media_path)
        await message.answer(f"Сохранено в журнал (ID {entry_id}).")
    except Exception as e:
        logger.error(f"Ошибка сохранения в журнал: {e}")
        await message.answer("Не удалось сохранить запись в журнал.")


async def cmd_journal(message: types.Message) -> None:
    """
    Показывает последние записи журнала с пагинацией: /journal [page]
    """
    chat_id = message.chat.id
    parts = (message.text or "").split()
    page = 1
    if len(parts) > 1 and parts[1].isdigit():
        page = int(parts[1])
    try:
        entries, total_pages = list_entries(chat_id, page=page, page_size=5)
        if not entries:
            await message.answer("Журнал пуст.")
            return
        lines = [f"Страница {page}/{total_pages}"]
        for e in entries:
            lines.append(
                f"#{e['id']} • {e['created_at']}\nQ: {e.get('question_text') or '-'}\nA: {e.get('answer_text') or '-'}\nМедиа: {e.get('media_count',0)}\n"
            )
        await message.answer("\n".join(lines))
    except Exception as e:
        logger.error(f"Ошибка чтения журнала: {e}")
        await message.answer("Не удалось получить записи журнала.")


async def handle_image_document(message: types.Message) -> None:
    """
    Обработчик изображений, отправленных как document (image/*).
    Сохраняет файл, запоминает как последнее фото, запускает Vision.
    """
    chat_id = message.chat.id
    user_id = message.from_user.id

    try:
        doc = message.document
        file = await bot.get_file(doc.file_id)

        buffer = BytesIO()
        await bot.download(file, destination=buffer)
        image_bytes = buffer.getvalue()

        import base64
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")

        media_dir = os.getenv("MEDIA_DIR", "media")
        Path(media_dir).mkdir(parents=True, exist_ok=True)
        ext = Path(file.file_path).suffix or ""
        filename = f"{doc.file_id}{ext or '.bin'}"
        save_path = Path(media_dir) / filename
        with open(save_path, "wb") as f:
            f.write(image_bytes)
        logger.info(f"Документ-изображение сохранено: {save_path}")

        mime_type = getattr(doc, "mime_type", "image/jpeg") or "image/jpeg"
        set_last_photo(chat_id, image_b64, mime_type, str(save_path))

        pending = get_pending_question(chat_id)
        caption = message.caption or ""
        if pending:
            question = pending
        else:
            question = build_vision_question(caption)

        # Сохраняем вопрос в историю
        add_message(chat_id, "user", question)

        await bot.send_chat_action(chat_id=chat_id, action="typing")
        vision_answer = await generate_vision_response(
            question=question,
            image_base64=image_b64,
            mime_type=mime_type,
        )

        if not vision_answer:
            await message.answer("Не удалось распознать изображение (документ). Попробуйте другое фото.")
            return

        await message.answer(vision_answer, parse_mode="HTML")
        logger.info(f"Отправлен Vision-ответ (document) пользователю {user_id}")

        # Сбрасываем pending вопрос (если был)
        clear_pending_question(chat_id)

        # Сохраняем ответ ассистента в историю
        add_message(chat_id, "assistant", vision_answer)

    except Exception as e:
        logger.error(f"Ошибка обработки image-document: {e}")
        await message.answer("Произошла ошибка при обработке файла-изображения. Попробуйте позже.")


async def handle_voice(message: types.Message) -> None:
    """
    Обработчик голосовых сообщений: распознает речь и отвечает как на текстовое сообщение.
    """
    chat_id = message.chat.id
    user_id = message.from_user.id

    try:
        voice = message.voice
        if not voice:
            await message.answer("Не удалось получить голосовое сообщение.")
            return

        file = await bot.get_file(voice.file_id)
        from io import BytesIO
        buffer = BytesIO()
        await bot.download(file, destination=buffer)
        audio_bytes = buffer.getvalue()

        await bot.send_chat_action(chat_id=chat_id, action="typing")
        text = await transcribe_audio(
            audio_bytes=audio_bytes,
            mime_type="audio/ogg",
            filename="voice.ogg",
        )

        if not text:
            await message.answer("Не удалось распознать голос. Отправьте текст или попробуйте еще раз.")
            return

        # Если есть свежее фото — отвечаем по фото + голосовому вопросу
        last_photo = get_last_photo(chat_id)
        if last_photo and text.strip():
            vision_answer = await generate_vision_response(
                question=text.strip(),
                image_base64=last_photo.get("image_base64", ""),
                mime_type=last_photo.get("mime_type", "image/jpeg"),
            )
            if vision_answer:
                from src.scenarios import add_clickable_links
                formatted = add_clickable_links(vision_answer)
                await message.answer(formatted, parse_mode="HTML")
                add_message(chat_id, "user", text)
                add_message(chat_id, "assistant", vision_answer)
                clear_last_photo(chat_id)
                return

        # Обрабатываем как обычный текст
        from src.scenarios import add_clickable_links
        add_message(chat_id, "user", text)
        messages = create_messages_for_llm(text, chat_id)
        response = await generate_response(messages, temperature=0.3)
        if response:
            formatted = add_clickable_links(response)
            await message.answer(formatted, parse_mode="HTML")
            add_message(chat_id, "assistant", response)
        else:
            await message.answer("Произошла ошибка при генерации ответа.")
    except Exception as e:
        logger.error(f"Ошибка обработки голосового: {e}")
        await message.answer("Произошла ошибка при обработке голосового. Попробуйте позже.")