# AI-агент проверки льготных кредитов — DS-модуль

Модуль интеллектуальной обработки документов для проекта **Сбер**.  
Автоматически классифицирует, извлекает данные и проверяет соответствие пакета документов условиям льготной программы.

---

## Быстрый старт (3 команды)

```bash
# 1. Установить зависимости
pip install -r requirements.txt

# 2. Запустить все тесты
pytest tests/ -v

# 3. Запустить пайплайн на тестовых документах
python run_demo.py
```

> Работает без API-ключей: LLM-проверка автоматически переключается на keyword-fallback.

---

## Переменные окружения

Скопируйте `.env.example` в `.env`:

```bash
cp .env.example .env
```

| Переменная | Описание | Обязательна |
|---|---|---|
| `OPENAI_API_KEY` | Ключ OpenAI-совместимого API для LLM-проверки | Нет |
| `GIGACHAT_API_KEY` | Ключ GigaChat (приоритет для прод-контура) | Нет |
| `LOG_LEVEL` | Уровень логирования: DEBUG / INFO / WARNING | Нет |

---

## Технологии и почему

| Технология | Причина выбора |
|---|---|
| **Python 3.11** | Нативный `match`, `Self`, улучшенный typing |
| **rapidfuzz** | Быстрый fuzzy-matching на Rust (x5 быстрее fuzzywuzzy) |
| **LangChain** | Абстракция над LLM — лёгкая замена GigaChat ↔ OpenAI, built-in retry |
| **pytest** | Стандарт индустрии, параметризация, фикстуры |
| **python-dotenv** | Конфигурация без хардкода секретов |

---

## Архитектура

```
files (filename, text)
        │
        ▼
┌──────────────────┐
│  classifier.py   │  → doc_type + confidence
│  TF-IDF keyword  │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  extractor.py    │  → amount, date, inn, contractor, subject
│  Regex + NLP     │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐    ┌──────────────────┐
│  compliance.py   │◄───│  fallback.py     │
│  LLM / keyword   │    │  keyword matching│
└────────┬─────────┘    └──────────────────┘
         │
         ▼
┌──────────────────┐
│ post_control.py  │  → расхождения по позициям
│ fuzzy matching   │
└────────┬─────────┘
         │
         ▼
  JSON-отчёт (pipeline.py)
```

**Пайплайн (pipeline.py):**  
`classify` → `extract` → `check_compliance` → `match_advance_closing` → JSON

**Fallback-логика:**  
LLM недоступна → `check_subject_fallback()` → keyword matching по списку категорий.  
Переключение автоматическое, без изменений в коде вызова.

---

## Структура проекта

```
├── src/
│   ├── extractor.py       # Часть 1: extract()
│   ├── classifier.py      # Часть 2: classify()
│   ├── compliance.py      # Часть 3: check_compliance()
│   ├── post_control.py    # Часть 4: match_advance_closing()
│   ├── pipeline.py        # Часть 5: run_pipeline()
│   ├── fallback.py        # keyword matching без API
│   └── prompts.py         # few-shot промпты для LLM
├── tests/
│   ├── test_extractor.py
│   ├── test_classifier.py
│   ├── test_compliance.py
│   └── test_post_control.py
├── dataset/               # 4 тестовых документа + README с ожидаемыми результатами
├── requirements.txt
├── .env.example
├── run_demo.py
└── RESULTS.md
```

---

## Примеры вызовов

```python
from src.extractor import extract
from src.classifier import classify
from src.compliance import check_compliance, Program
from src.pipeline import run_pipeline

# Извлечение данных
r = extract("Сумма: 1 250 000,00 руб. ИНН 7701234567")
print(r.amount.value)      # 1250000.0
print(r.inn.value)         # '7701234567'

# Классификация
c = classify("Счёт на оплату №12 от 01.03.2025 К оплате: 950 000 ₽")
print(c.doc_type)          # 'invoice'
print(c.confidence)        # 0.74

# Полный пайплайн
import pathlib
files = [
    (p.name, p.read_text(encoding="utf-8"))
    for p in pathlib.Path("dataset").glob("*.txt")
]
result = run_pipeline(files, Program.FEDERAL)
print(result["status"])         # 'approved'
print(result["extracted"])      # {'contractor': ..., 'amount': ..., ...}
```

---

## Запуск тестов с покрытием

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```
