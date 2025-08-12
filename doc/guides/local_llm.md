## Локальные модели (LLM / Vision) через Ollama

### Установка Ollama
1) Скачайте и установите Ollama: https://ollama.ai/
2) Запустите сервис Ollama (он слушает по умолчанию http://127.0.0.1:11434)

### Модели
- Текст (LLM): `llama3:instruct`
- Vision: `llama3.2-vision`

Загрузка моделей (в терминале):
```
ollama pull llama3:instruct
ollama pull llama3.2-vision
```

### Запуск через Docker Compose

Есть облегчённый compose для локального запуска Ollama:

```
docker compose -f docker-compose.local.yml up -d
```

Далее загрузите модели внутрь контейнера (один из вариантов):

```
docker exec -it ollama ollama pull llama3.1:8b-instruct
docker exec -it ollama ollama pull llama3.2-11b-vision
```

Модели сохраняются в томе и повторно не скачиваются при перезапуске.

### Настройки .env
```
LLM_PROVIDER=local
VISION_PROVIDER=local
OLLAMA_BASE_URL=http://127.0.0.1:11434
LLM_LOCAL_MODEL=llama3:instruct
VISION_LOCAL_MODEL=llama3.2-vision
```

### Примечания
- Локальный ASR (транскрибация) настроен через faster-whisper (см. `doc/guides/local_asr.md`).
- Для Vision отправляем base64 изображения; Ollama ожидает `images: [<base64>]` в сообщении.
- Если нужен другой набор моделей — укажите соответствующие значения в `.env`.

## Локальная LLM (Windows): запуск через Ollama

Этот гайд объясняет, как запустить SnapSplain с локальной LLM для приватности и офлайн-режима.

### Требования

- Windows 10/11, PowerShell 7+
- Установленный проект (см. `Makefile`: `make setup`, `make run`)
- Установленный Ollama для Windows (`https://ollama.com/download`)

### 1) Установка Ollama и моделей

Установите Ollama и перезапустите PowerShell. Затем загрузите модель(и):

```powershell
ollama pull llama3.1:8b-instruct-q4_0
# или
ollama pull qwen2.5:7b-instruct-q4_0
```

Если служба не запустилась автоматически:

```powershell
ollama serve
```

Проверка доступности:

```powershell
curl http://127.0.0.1:11434/api/tags | cat
```

### 2) Настройка .env

Скопируйте `env.example` в `.env` и добавьте/измените переменные:

```
LLM_PROVIDER=local
LOCAL_LLM_BASE_URL=http://127.0.0.1:11434
LOCAL_LLM_MODEL=llama3.1:8b-instruct-q4_0
```

Если хотите полностью исключить облачные вызовы LLM, не указывайте `OPENROUTER_API_KEY`.

### 3) Запуск

```powershell
make setup
make run
```

Либо напрямую:

```powershell
.\.venv\Scripts\python src\main.py
```

### Переключение модели

- Список локальных моделей: `ollama list`
- Смена модели: обновите `LOCAL_LLM_MODEL` в `.env` и перезапустите приложение

### Типичные проблемы

- Порт 11434 занят: смените порт Ollama и `LOCAL_LLM_BASE_URL`.
- Медленно/не хватает памяти: используйте квантованные модели (q4_0), напр. `qwen2.5:7b-instruct-q4_0`.
- Нет ответа: проверьте `curl http://127.0.0.1:11434/api/tags`, логи приложения и `LLM_PROVIDER=local`.

### Приватность

При `LLM_PROVIDER=local` текстовые запросы обрабатываются локально; медиа и записи сохраняются на вашей машине (см. `doc/vision.md`).
