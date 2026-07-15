"""
post_control.py — Постконтроль авансовых платежей.

Сопоставляет позиции авансового платежа с закрывающим документом.
Часть 4 тестового задания Data Scientist.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Optional


try:
    from rapidfuzz import fuzz
    _HAVE_RAPIDFUZZ = True
except ImportError:
    _HAVE_RAPIDFUZZ = False


# Порог fuzzy-совпадения названий позиций (0.0–1.0)
FUZZY_THRESHOLD: float = 0.60


@dataclass
class LineItem:
    """Позиция из документа (счёта или закрывающего документа)."""

    name: str
    quantity: float
    unit: str
    price: float
    total: float


@dataclass
class MatchDiscrepancy:
    """Одно расхождение при постконтроле."""

    type: Literal[
        "amount_mismatch",
        "quantity_short",
        "nomenclature_mismatch",
        "deadline_exceeded",
        "item_missing",
    ]
    details: str
    delta: Optional[float] = None  # Числовое отклонение, если применимо


@dataclass
class PostControlResult:
    """Результат постконтроля."""

    is_matched: bool
    discrepancies: list[MatchDiscrepancy] = field(default_factory=list)
    coverage: float = 0.0  # Доля позиций, которые удалось сопоставить
    summary: str = ""


# ── Fuzzy matching ────────────────────────────────────────────────────────────

def _normalize_name(name: str) -> str:
    """Нормализует название позиции для сравнения."""
    name = name.lower().strip()
    # Убираем скобки с пояснениями и размерами
    name = re.sub(r"\([^)]*\)", " ", name)
    # Убираем ГОСТ, ТУ, артикулы
    name = re.sub(r"(?:гост|ту|арт\.?|артикул)\s*[\d\-\.]+", " ", name)
    # Нормализуем дефисы
    name = re.sub(r"[\-–—]", "-", name)
    # Схлопываем пробелы
    name = re.sub(r"\s+", " ", name).strip()
    return name


def _fuzzy_similarity(a: str, b: str) -> float:
    """
    Возвращает коэффициент похожести двух строк (0.0–1.0).
    Использует rapidfuzz если доступен, иначе — простой Jaccard по словам.
    """
    a_norm = _normalize_name(a)
    b_norm = _normalize_name(b)

    if _HAVE_RAPIDFUZZ:
        # token_sort_ratio нечувствителен к порядку слов
        return fuzz.token_sort_ratio(a_norm, b_norm) / 100.0

    # Fallback: Jaccard по биграммам
    def bigrams(s: str) -> set:
        s = s.replace(" ", "_")
        return {s[i:i+2] for i in range(len(s) - 1)}

    set_a = bigrams(a_norm)
    set_b = bigrams(b_norm)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _find_best_match(
    advance_item: LineItem,
    closing_items: list[LineItem],
) -> tuple[Optional[LineItem], float]:
    """
    Ищет наиболее похожую позицию в closing_items.
    Возвращает (best_match, similarity_score).
    """
    best: Optional[LineItem] = None
    best_score = 0.0
    for ci in closing_items:
        score = _fuzzy_similarity(advance_item.name, ci.name)
        if score > best_score:
            best_score = score
            best = ci
    return best, best_score


# ── Основная функция ──────────────────────────────────────────────────────────

def match_advance_closing(
    advance_items: list[LineItem],
    closing_items: list[LineItem],
    advance_total: float,
    closing_total: float,
    tolerance_pct: float = 0.01,
) -> PostControlResult:
    """
    Сопоставляет позиции авансового платежа с закрывающим документом.

    Проверяет:
      - Расхождение итоговых сумм
      - Количество по каждой позиции
      - Соответствие названий позиций (fuzzy matching)
      - Отсутствие позиций в закрывающем документе

    Args:
        advance_items: Позиции из счёта / платёжного документа.
        closing_items: Позиции из УПД / накладной / акта.
        advance_total: Итоговая сумма авансового платежа.
        closing_total: Итоговая сумма закрывающего документа.
        tolerance_pct: Допустимое расхождение сумм (по умолчанию 1%).

    Returns:
        PostControlResult с флагом is_matched и списком расхождений.

    Example:
        >>> advance = [LineItem("Удобрение NPK", 10.0, "т", 50000.0, 500000.0)]
        >>> closing = [LineItem("Удобрения NPK 16-16-16", 10.0, "т", 50000.0, 500000.0)]
        >>> r = match_advance_closing(advance, closing, 500000.0, 500000.0)
        >>> r.is_matched
        True
    """
    discrepancies: list[MatchDiscrepancy] = []

    # 1. Проверяем итоговые суммы
    if advance_total > 0:
        diff_pct = abs(advance_total - closing_total) / advance_total
        if diff_pct > tolerance_pct:
            delta = closing_total - advance_total
            discrepancies.append(MatchDiscrepancy(
                type="amount_mismatch",
                details=(
                    f"Итоговая сумма: аванс {advance_total:,.0f} ₽, "
                    f"закрывающий {closing_total:,.0f} ₽, "
                    f"расхождение {diff_pct:.1%}"
                ),
                delta=delta,
            ))

    # 2. Сопоставляем позиции
    matched_count = 0
    used_closing_indices: set[int] = set()

    for ai in advance_items:
        best_match, score = _find_best_match(ai, closing_items)

        if best_match is None or score < FUZZY_THRESHOLD:
            discrepancies.append(MatchDiscrepancy(
                type="item_missing",
                details=f"Позиция '{ai.name}' не найдена в закрывающем документе",
                delta=None,
            ))
            continue

        # Нашли совпадение
        ci_index = closing_items.index(best_match)
        used_closing_indices.add(ci_index)
        matched_count += 1

        # Проверяем, что название достаточно похоже
        if score < 0.85:
            discrepancies.append(MatchDiscrepancy(
                type="nomenclature_mismatch",
                details=(
                    f"Названия позиций похожи, но не идентичны: "
                    f"'{ai.name}' ↔ '{best_match.name}' "
                    f"(схожесть {score:.0%})"
                ),
                delta=score,
            ))

        # Проверяем количество
        if best_match.quantity < ai.quantity * (1 - tolerance_pct):
            delta_qty = ai.quantity - best_match.quantity
            discrepancies.append(MatchDiscrepancy(
                type="quantity_short",
                details=(
                    f"Недопоставка по позиции '{ai.name}': "
                    f"оплачено {ai.quantity} {ai.unit}, "
                    f"поставлено {best_match.quantity} {ai.unit}"
                ),
                delta=delta_qty,
            ))

    coverage = matched_count / len(advance_items) if advance_items else 1.0
    errors = [d for d in discrepancies if d.type in (
        "amount_mismatch", "quantity_short", "item_missing"
    )]
    is_matched = len(errors) == 0

    if is_matched:
        summary = (
            f"Постконтроль пройден. Сопоставлено {matched_count}/{len(advance_items)} позиций. "
            f"Суммы совпадают."
        )
    else:
        summary = (
            f"Обнаружены расхождения: {len(errors)} критичных нарушений. "
            f"Сопоставлено {matched_count}/{len(advance_items)} позиций."
        )

    return PostControlResult(
        is_matched=is_matched,
        discrepancies=discrepancies,
        coverage=coverage,
        summary=summary,
    )
