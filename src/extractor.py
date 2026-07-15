"""
extractor.py — Извлечение структурированных данных из текста документа.

Часть 1 тестового задания Data Scientist.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


# ── Словари для разбора сумм прописью ────────────────────────────────────────
_ONES = {
    "один": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4,
    "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
    "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16,
    "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400,
    "пятьсот": 500, "шестьсот": 600, "семьсот": 700, "восемьсот": 800,
    "девятьсот": 900,
}
_MULTIPLIERS = {
    "тысяч": 1_000, "тысячу": 1_000, "тысячи": 1_000,
    "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000,
    "миллиард": 1_000_000_000,
}
_MONTH_RU = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4,
    "мая": 5, "июня": 6, "июля": 7, "августа": 8,
    "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}


@dataclass
class FieldResult:
    """Результат извлечения одного поля."""

    value: Optional[str | float]
    confidence: float  # 0.0 – 1.0
    raw_match: Optional[str]  # что именно нашли в тексте


@dataclass
class ExtractionResult:
    """Результат извлечения всех ключевых полей из документа."""

    amount: FieldResult       # число (float)
    date: FieldResult         # ISO-строка YYYY-MM-DD
    inn: FieldResult          # 10 или 12 цифр
    contractor: FieldResult   # наименование контрагента
    subject: FieldResult      # предмет оплаты / договора
    payment_term: FieldResult # срок оплаты (кол-во дней или дата)


# ── Вспомогательные функции ───────────────────────────────────────────────────

def _empty() -> FieldResult:
    """Пустой результат — поле не найдено."""
    return FieldResult(value=None, confidence=0.0, raw_match=None)


def _clean_amount_str(raw: str) -> float:
    """
    Нормализует строку суммы к float.

    Поддерживает:
      - '1 250 000,00' (пробел-разделитель тысяч, запятая — дробная)
      - '1250000.00'
      - '1,250,000.00' (западный)
      - '1.25 млн'
    """
    raw = raw.strip()
    # Сокращения типа '1.25 млн'
    mln_match = re.match(r"([\d]+(?:[.,][\d]+)?)\s*млн", raw, re.IGNORECASE)
    if mln_match:
        return float(mln_match.group(1).replace(",", ".")) * 1_000_000

    # Убираем символы валюты и пробелы
    raw = re.sub(r"[₽ruбRUB\s]", "", raw, flags=re.IGNORECASE)
    # Западный формат: 1,250,000.00 → убрать запятые
    if re.match(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$", raw):
        raw = raw.replace(",", "")
    else:
        # Русский формат: 1 250 000,00 → убрать пробелы, заменить запятую
        raw = raw.replace(",", ".")
    return float(raw)


def _parse_amount_words(text: str) -> Optional[float]:
    """
    Пытается разобрать сумму прописью из текста.
    Возвращает float или None.
    """
    text_lower = text.lower()
    total = 0
    current = 0
    found = False

    tokens = re.split(r"\s+", text_lower)
    for token in tokens:
        token = token.strip("(),.")
        if token in _ONES:
            current += _ONES[token]
            found = True
        elif token in _MULTIPLIERS:
            mult = _MULTIPLIERS[token]
            if current == 0:
                current = 1
            total += current * mult
            current = 0
            found = True
    if found:
        return float(total + current)
    return None


def _extract_amount(text: str) -> FieldResult:
    """
    Извлекает денежную сумму из текста.
    Обрабатывает форматы: цифровой и прописью.
    При расхождении — confidence < 0.5.
    """
    patterns = [
        # 1,250,000.00 RUB (западный — должен идти ДО простого \d+\.\d{2})
        r"(\d{1,3}(?:,\d{3})+(?:\.\d{2})?)\s*(?:RUB|руб|₽)",
        # 1 250 000,00 руб. / 1 250 000,00 ₽
        r"(\d[\d\s]{1,15}[\d][,\.]\d{2})\s*(?:руб|₽|RUB|rub)",
        # 1250000.00 ₽
        r"(\d+\.\d{2})\s*(?:₽|руб|RUB)",
        # 1.25 млн руб.
        r"(\d+(?:[.,]\d+)?\s*млн)\s*(?:руб|₽|RUB)?",
        # просто большое число рядом со словом сумма/итого
        r"(?:сумма|итого|к оплате)[:\s]+(\d[\d\s]{2,}[\d])",
    ]

    digit_value: Optional[float] = None
    raw_match: Optional[str] = None
    confidence = 0.0

    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                digit_value = _clean_amount_str(m.group(1))
                raw_match = m.group(0)
                confidence = 0.9
                break
            except (ValueError, IndexError):
                continue

    # Ищем сумму прописью в скобках: 950 000 (девятьсот пятьдесят тысяч) рублей
    words_match = re.search(
        r"(\d[\d\s]*\d)\s*\(([^)]+)\)\s*(?:рублей|руб\.?)",
        text,
        re.IGNORECASE,
    )
    if words_match:
        try:
            digit_str = words_match.group(1).replace(" ", "")
            digit_v = float(digit_str)
            words_v = _parse_amount_words(words_match.group(2))
            if words_v is not None:
                if digit_value is None:
                    digit_value = digit_v
                    raw_match = words_match.group(0)
                    confidence = 0.85
                # Проверяем совпадение цифр и прописи
                if abs(digit_v - words_v) / max(digit_v, 1) > 0.01:
                    confidence = min(confidence, 0.45)
                    raw_match = (
                        f"РАСХОЖДЕНИЕ: цифры={digit_v}, пропись={words_v}"
                    )
        except (ValueError, AttributeError):
            pass

    if digit_value is None:
        return _empty()
    return FieldResult(value=digit_value, confidence=confidence, raw_match=raw_match)


def _extract_date(text: str) -> FieldResult:
    """
    Извлекает дату из текста. Поддерживаемые форматы:
      DD.MM.YYYY, D месяц YYYY г., MM/DD/YY (как DD/MM/YY), YYYY-MM-DD,
      «дата заключения: 15 февраля 2025 года»
    """
    # ISO 8601
    m = re.search(r"\b(20\d{2})-(0[1-9]|1[0-2])-([0-2]\d|3[01])\b", text)
    if m:
        return FieldResult(
            value=m.group(0),
            confidence=0.95,
            raw_match=m.group(0),
        )

    # DD.MM.YYYY
    m = re.search(r"\b([0-2]?\d)\.(0[1-9]|1[0-2])\.(20\d{2})\b", text)
    if m:
        day, month, year = m.group(1), m.group(2), m.group(3)
        iso = f"{year}-{month.zfill(2)}-{day.zfill(2)}"
        return FieldResult(value=iso, confidence=0.92, raw_match=m.group(0))

    # D месяц YYYY г.
    m = re.search(
        r"\b(\d{1,2})\s+(" + "|".join(_MONTH_RU.keys()) + r")\s+(20\d{2})",
        text,
        re.IGNORECASE,
    )
    if m:
        day = int(m.group(1))
        month = _MONTH_RU[m.group(2).lower()]
        year = int(m.group(3))
        iso = f"{year}-{month:02d}-{day:02d}"
        return FieldResult(value=iso, confidence=0.9, raw_match=m.group(0))

    # MM/DD/YY (трактуем как DD/MM/YY)
    m = re.search(r"\b(0[1-9]|1[0-2])/(0[1-9]|[12]\d|3[01])/(\d{2})\b", text)
    if m:
        day, month, year_short = m.group(2), m.group(1), m.group(3)
        year = f"20{year_short}"
        iso = f"{year}-{month.zfill(2)}-{day.zfill(2)}"
        return FieldResult(value=iso, confidence=0.75, raw_match=m.group(0))

    return _empty()


def _extract_inn(text: str) -> FieldResult:
    """
    Извлекает ИНН (10 или 12 цифр) из текста.
    """
    m = re.search(r"\bИНН\s*[:\s]?(\d{10}|\d{12})\b", text, re.IGNORECASE)
    if m:
        return FieldResult(value=m.group(1), confidence=0.95, raw_match=m.group(0))

    # ИНН без явной метки (только 10 или 12 цифр подряд)
    m = re.search(r"\b(\d{10}|\d{12})\b", text)
    if m:
        return FieldResult(value=m.group(1), confidence=0.5, raw_match=m.group(0))

    return _empty()


# Паттерны для типов организаций
_ORG_TYPES = (
    r"(?:ООО|ОАО|ЗАО|ПАО|АО|ИП|ФГУП|МУП|НКО|КФХ)"
)


def _extract_contractor(text: str) -> FieldResult:
    """
    Извлекает наименование контрагента из текста.
    """
    # ООО «Название» или ООО "Название"
    m = re.search(
        _ORG_TYPES + r'\s+[«""]([^»""]{2,60})[»""]',
        text,
        re.IGNORECASE,
    )
    if m:
        full = m.group(0).strip()
        return FieldResult(value=full, confidence=0.9, raw_match=full)

    # Поставщик / Продавец / Исполнитель: ООО ...
    m = re.search(
        r"(?:Поставщик|Продавец|Исполнитель|Получатель|Контрагент)[:\s]+("
        + _ORG_TYPES
        + r"[^\n,]{2,80})",
        text,
        re.IGNORECASE,
    )
    if m:
        val = m.group(1).strip()
        return FieldResult(value=val, confidence=0.8, raw_match=m.group(0))

    # Просто тип организации без кавычек
    m = re.search(_ORG_TYPES + r"\s+([А-ЯЁа-яёA-Za-z][^\n,]{2,60})", text)
    if m:
        val = m.group(0).strip()
        return FieldResult(value=val, confidence=0.6, raw_match=val)

    return _empty()


def _extract_subject(text: str) -> FieldResult:
    """
    Извлекает предмет оплаты или договора.
    """
    patterns = [
        r"(?:предмет\s+(?:договора|оплаты|контракта))[:\s]+([^\n.]{5,150})",
        r"(?:наименование\s+(?:товара|работ|услуг))[:\s]+([^\n.]{5,150})",
        r"(?:поставка|оказание|выполнение\s+работ)[:\s«]([^\n».]{5,150})",
        r"(?:договор\s+(?:поставки|оказания|выполнения))\s+([^\n,]{5,100})",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            val = m.group(1).strip().rstrip(".,;")
            return FieldResult(value=val, confidence=0.8, raw_match=m.group(0))
    return _empty()


def _extract_payment_term(text: str) -> FieldResult:
    """
    Извлекает срок оплаты: количество дней или конкретную дату.
    """
    # «в течение N рабочих/календарных дней»
    m = re.search(
        r"в\s+течение\s+(\d+)\s+(?:рабочих|календарных)?\s*дней",
        text,
        re.IGNORECASE,
    )
    if m:
        return FieldResult(
            value=f"{m.group(1)} дней",
            confidence=0.88,
            raw_match=m.group(0),
        )

    # «срок оплаты: DD.MM.YYYY»
    m = re.search(
        r"(?:срок\s+оплаты|оплатить\s+до)[:\s]+([0-3]?\d\.[01]\d\.20\d{2})",
        text,
        re.IGNORECASE,
    )
    if m:
        return FieldResult(value=m.group(1), confidence=0.85, raw_match=m.group(0))

    return _empty()


# ── Публичный API ─────────────────────────────────────────────────────────────

def extract(text: str) -> ExtractionResult:
    """
    Извлекает ключевые поля из текста документа.

    Args:
        text: Полный текст документа (после OCR или прямого парсинга).

    Returns:
        ExtractionResult с полями amount, date, inn, contractor, subject,
        payment_term. Поля, которые не удалось найти: value=None,
        confidence=0.0.

    Example:
        >>> r = extract("Сумма: 1 250 000,00 руб.")
        >>> r.amount.value
        1250000.0
    """
    return ExtractionResult(
        amount=_extract_amount(text),
        date=_extract_date(text),
        inn=_extract_inn(text),
        contractor=_extract_contractor(text),
        subject=_extract_subject(text),
        payment_term=_extract_payment_term(text),
    )
