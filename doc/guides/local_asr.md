## Локальная транскрибация (ASR) с faster-whisper

Этот гайд поможет запустить распознавание речи локально без VPN и облачных ключей.

### Что используем
- Библиотека: `faster-whisper`
- Движок: Whisper (локально)
- Поддержка в проекте: `ASR_PROVIDER=local`

### Установка
1) Установите ffmpeg (нужен для работы с аудио):
   - Windows (Chocolatey):
     - Установите choco: https://chocolatey.org/install
     - В консоли администратора: `choco install ffmpeg -y`
   - Либо скачайте сборку: https://www.gyan.dev/ffmpeg/builds/ и добавьте `bin` в PATH

2) Установите Python-зависимость (опциональный extra asr-local):
```
# через uv
uv pip install -e .[asr-local]

# или через pip
python -m pip install -e .[asr-local]
```

### Настройки .env
В корне проекта в `.env` укажите:
```
ASR_PROVIDER=local
# Модель: small | medium | large-v3 (выбирайте по ресурсам)
ASR_LOCAL_MODEL=small
# Устройство: cpu | gpu
ASR_LOCAL_DEVICE=cpu
# Тип вычислений: int8 | float16 (для GPU)
ASR_LOCAL_COMPUTE=int8
```

Опционально можно указать `ASR_MODEL` (будет игнорироваться в режиме `local`).

### Запуск и проверка
1) Запустите бота:
```
make run
```
2) В Telegram отправьте голосовое сообщение.
3) В логах ожидается:
```
INFO:src.llm:ASR(local) запуск: model=..., device=..., compute=...
INFO:src.llm:ASR(local) распознал N символов
```

### Выбор модели
- `small` — быстро и экономно по памяти, ниже точность
- `medium` — баланс
- `large-v3` — лучшая точность, требует больше RAM/VRAM

### Советы по производительности
- На GPU используйте `ASR_LOCAL_DEVICE=gpu` и `ASR_LOCAL_COMPUTE=float16`
- Для CPU оставьте `int8` (по умолчанию)

### Частые проблемы
- "faster-whisper не установлен": установите `pip install faster-whisper`
- ffmpeg не найден: проверьте PATH или переустановите ffmpeg
- Пустая транскрибация: проверьте качество/длину аудио; попробуйте модель побольше



