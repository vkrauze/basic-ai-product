# LLM-ассистент для консультаций клиентов в Telegram

Ассистент SnapSplain: принимает текст/фото/голос, даёт короткие ответы и умеет сохранять их в «Дневник». Поддерживает облако (OpenRouter) и локальные модели (LM Studio, опционально ASR локально).

См. концепцию и цели в `doc/product_idea.md`, техническое видение — в `doc/vision.md`, план — в `doc/tasklist.md`.

## Быстрый старт

### Предварительные требования
- Python 3.9+
- uv: `pip install uv`
- Токен Telegram-бота (см. `doc/guides/botfather.md`)
- Опционально для локальных моделей:
  - LM Studio (запуск локального OpenAI-совместимого API)
  - ffmpeg (для локального ASR)

### Установка
1) Клонируйте проект и перейдите в директорию:
```bash
git clone <url-репозитория>
cd basic-ai-product
```

2) Создайте `.env` на основе `env.example` и заполните переменные. Минимум для запуска с LM Studio:
```env
TELEGRAM_BOT_TOKEN=<ваш_токен_бота>
LOG_LEVEL=INFO

LLM_PROVIDER=lmstudio
VISION_PROVIDER=lmstudio
LMSTUDIO_BASE_URL=http://127.0.0.1:1234/v1
# Названия моделей возьмите из UI LM Studio
LLM_LMSTUDIO_MODEL=llama3.1-instruct
VISION_LMSTUDIO_MODEL=qwen2.5-vl-7b
```

Альтернатива (облако через OpenRouter):
```env
TELEGRAM_BOT_TOKEN=<ваш_токен_бота>
OPENROUTER_API_KEY=<ключ_OpenRouter>
LLM_PROVIDER=cloud
VISION_PROVIDER=cloud
```

3) Установите зависимости:
```bash
make setup
```

### Запуск
```bash
make run
```
Остановить: `Ctrl+C`.

## Локальные модели

### LM Studio (рекомендуется для локального режима)
1) Запустите LM Studio и API-сервер (обычно `http://127.0.0.1:1234/v1`).
2) Выберите/загрузите модели в UI LM Studio.
3) Укажите в `.env`:
```env
LLM_PROVIDER=lmstudio
VISION_PROVIDER=lmstudio
LMSTUDIO_BASE_URL=http://127.0.0.1:1234/v1
LLM_LMSTUDIO_MODEL=<имя_текстовой_модели>
VISION_LMSTUDIO_MODEL=<имя_vision_модели>
```

### Облако (OpenRouter)
Минимум:
```env
OPENROUTER_API_KEY=...
LLM_PROVIDER=cloud
VISION_PROVIDER=cloud
```
Модель Vision по умолчанию задаётся `VISION_MODEL`.

### Локальный ASR (опционально)
Установка дополнительной зависимости:
```bash
make setup-local-asr
# или
uv pip install -e ".[asr-local]"
```
Требуется ffmpeg (Windows):
```powershell
winget install Gyan.FFmpeg
```
В `.env`:
```env
ASR_PROVIDER=local
ASR_LOCAL_MODEL=small
```

## Команды
- Установка: `make setup`
- Запуск: `make run`
- Тесты: `make test`
- Очистка venv: `make clean`

## Тестирование
```bash
make test
```
Smoke-тест в Telegram:
- Отправьте `/start`
- Отправьте текст/фото/голос

## Конфигурация (.env)
Полный список переменных и комментарии — в `env.example`. Ключевые:
- `TELEGRAM_BOT_TOKEN`, `LOG_LEVEL`
- Провайдеры: `LLM_PROVIDER` | `VISION_PROVIDER` | `ASR_PROVIDER` = `cloud` | `lmstudio` | `local`
- LM Studio: `LMSTUDIO_BASE_URL`, `LLM_LMSTUDIO_MODEL`, `VISION_LMSTUDIO_MODEL`
- OpenRouter: `OPENROUTER_API_KEY`, `VISION_MODEL`
- Медиа/журнал: `MEDIA_DIR`, `JOURNAL_DB`

## Полезные ссылки
- Идея и сценарии: `doc/product_idea.md`
- Тех. видение и архитектура: `doc/vision.md`
- Plan/Tasklist: `doc/tasklist.md`
- Docker запуск: `doc/guides/docker.md`