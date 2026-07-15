"""
classifier.py — Классификация типа документа по тексту.

Часть 2 тестового задания Data Scientist.
Подход: TF-IDF keyword scoring с порогом на top2_gap.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal


DocType = Literal["contract", "specification", "invoice", "act_upd", "closing", "unknown"]

# Проходной порог разрыва между 1-м и 2-м скором.
# При top2_gap < DEFAULT_THRESHOLD возвращается 'unknown'.
# Значение 0.15 выбрано на тестовых данных как баланс между:
#   - слишком высоким (много unknown, но высокая precision)
#   - слишком низким (мало unknown, но риск ошибочной классификации)
DEFAULT_THRESHOLD: float = 0.15


# Сигнальные слова для каждого типа документа
_KEYWORD_WEIGHTS: dict[str, list[tuple[str, float]]] = {
    "contract": [
        ("договор", 3.0),
        ("контракт", 2.5),
        ("соглашение", 2.0),
        ("поставщик", 1.5),
        ("покупатель", 1.5),
        ("предмет договора", 3.0),
        ("стороны", 1.2),
        ("обязуется", 1.8),
        ("исполнитель", 1.2),
        ("заказчик", 1.2),
        ("расторжени", 1.5),
        ("форс-мажор", 1.8),
    ],
    "specification": [
        ("спецификация", 4.0),
        ("приложение", 1.5),
        ("номенклатура", 2.5),
        ("наименование товара", 3.0),
        ("количество", 1.8),
        ("единица измерения", 2.0),
        ("ед.изм", 2.0),
        ("цена за единицу", 2.5),
        ("итого", 1.2),
        ("стоимость", 1.5),
    ],
    "invoice": [
        ("счёт на оплату", 4.0),
        ("счет на оплату", 4.0),
        ("счёт №", 3.5),
        ("счет №", 3.5),
        ("получатель", 2.0),
        ("плательщик", 2.0),
        ("расчётный счёт", 2.5),
        ("расчетный счет", 2.5),
        ("бик", 2.0),
        ("кбк", 1.5),
        ("инн/кпп", 2.0),
        ("к оплате", 2.5),
        ("назначение платежа", 2.0),
    ],
    "act_upd": [
        ("универсальный передаточный документ", 4.0),
        ("упд", 3.5),
        ("акт выполненных работ", 4.0),
        ("акт приёмки", 3.5),
        ("акт приемки", 3.5),
        ("акт сдачи", 3.0),
        ("товар передан", 2.5),
        ("услуги оказаны", 2.5),
        ("работы выполнены", 2.5),
        ("подпись", 1.5),
        ("печать", 1.5),
        ("грузоотправитель", 2.0),
        ("грузополучатель", 2.0),
    ],
    "closing": [
        ("товарная накладная", 4.0),
        ("торг-12", 3.5),
        ("тн ", 2.0),
        ("накладная", 2.5),
        ("транспортная накладная", 3.5),
        ("ттн", 3.0),
        ("отпустил", 2.0),
        ("получил", 1.5),
        ("закрывающий", 2.5),
        ("подтверждение поставки", 3.0),
        ("акт о приёмке товара", 3.0),
    ],
}


@dataclass
class ClassificationResult:
    """Результат классификации документа."""

    doc_type: DocType
    confidence: float    # 0.0 – 1.0
    top2_gap: float      # разрыв между 1-м и 2-м скором (до нормировки)
    explanation: str     # 1–2 предложения


def _score_text(text: str, keywords: list[tuple[str, float]]) -> float:
    """
    Считает взвешенный скор совпадений ключевых слов в тексте.
    Учитывает частоту (TF) с логарифмическим сглаживанием.
    """
    text_lower = text.lower()
    score = 0.0
    for keyword, weight in keywords:
        count = len(re.findall(re.escape(keyword.lower()), text_lower))
        if count > 0:
            # TF с логарифмическим сглаживанием: log(1 + count)
            score += weight * math.log1p(count)
    return score


def classify(text: str, threshold: float = DEFAULT_THRESHOLD) -> ClassificationResult:
    """
    Классифицирует тип документа по тексту.

    Если разрыв top2_gap < threshold — возвращает doc_type='unknown',
    чтобы избежать ненадёжной классификации.

    Args:
        text: Текст документа.
        threshold: Минимальный разрыв между 1-м и 2-м скором.
                   При top2_gap < threshold → 'unknown'.
                   По умолчанию DEFAULT_THRESHOLD = 0.15.

    Returns:
        ClassificationResult с типом, уверенностью и объяснением.

    Example:
        >>> r = classify("Счёт на оплату №12 от 01.03.2025")
        >>> r.doc_type
        'invoice'
    """
    scores: dict[str, float] = {}
    for doc_type, keywords in _KEYWORD_WEIGHTS.items():
        scores[doc_type] = _score_text(text, keywords)

    sorted_types = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    best_type, best_score = sorted_types[0]
    second_type, second_score = sorted_types[1]

    total_score = sum(scores.values())
    if total_score == 0:
        return ClassificationResult(
            doc_type="unknown",
            confidence=0.0,
            top2_gap=0.0,
            explanation="В тексте не найдено ключевых слов ни одного типа документа.",
        )

    # Нормированный скор → уверенность
    confidence = best_score / total_score
    top2_gap = (best_score - second_score) / total_score

    if top2_gap < threshold:
        return ClassificationResult(
            doc_type="unknown",
            confidence=confidence,
            top2_gap=top2_gap,
            explanation=(
                f"Документ неоднозначен: разрыв между '{best_type}' и "
                f"'{second_type}' ({top2_gap:.2f}) ниже порога {threshold}. "
                "Требуется ручная проверка."
            ),
        )

    # Формируем объяснение на основе топ-сигналов
    top_keywords = [kw for kw, _ in _KEYWORD_WEIGHTS[best_type][:3]]
    return ClassificationResult(
        doc_type=best_type,  # type: ignore[arg-type]
        confidence=min(confidence, 0.98),
        top2_gap=top2_gap,
        explanation=(
            f"Документ определён как '{best_type}' (уверенность {confidence:.0%}). "
            f"Ключевые маркеры: {', '.join(top_keywords[:3])}."
        ),
    )
