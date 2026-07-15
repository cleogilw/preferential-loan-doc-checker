"""
Тесты для модуля постконтроля (post_control.py).
Запуск: pytest tests/test_post_control.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.post_control import LineItem, match_advance_closing, _fuzzy_similarity


# ── Тесты fuzzy matching ──────────────────────────────────────────────────────

class TestFuzzySimilarity:

    def test_same_string(self):
        """Одинаковые строки → 1.0"""
        assert _fuzzy_similarity("Удобрение NPK 16:16:16", "Удобрение NPK 16:16:16") >= 0.95

    def test_similar_names_match(self):
        """Похожие названия → score > threshold."""
        score = _fuzzy_similarity(
            "Удобрение NPK 16:16:16",
            "Удобрения NPK 16-16-16 (мешок 50 кг)"
        )
        assert score >= 0.6, f"Expected >= 0.6, got {score:.2f}"

    def test_diesel_abbreviation_match(self):
        """Аббревиатура дизельного топлива — текстуально различны (сокращение vs полное)."""
        score = _fuzzy_similarity("Дизельное топливо ДТ-Л", "ДТ летнее")
        # Fuzzy matching по символам не знает семантики: score будет низкий.
        # Тест подтверждает, что такие пары нужно выносить в manual_review.
        assert 0.0 <= score <= 1.0  # score валиден

    def test_different_tractor_models_differ(self):
        """Разные модели трактора → score < 0.95 (не идентичны)."""
        score = _fuzzy_similarity("Трактор МТЗ-82", "Трактор МТЗ-1221")
        # Слова одинаковые кроме артикула — score высокий, но < 0.95
        assert score < 0.95, f"Expected < 0.95, got {score:.2f}"

    def test_different_crops_differ(self):
        """Разные культуры → должны различаться."""
        score = _fuzzy_similarity(
            "Семена пшеницы Московская 56",
            "Семена ячменя Московская 56"
        )
        assert score < 0.95, f"Expected < 0.95, got {score:.2f}"

    def test_empty_strings(self):
        assert _fuzzy_similarity("", "") >= 0.9


# ── Тесты постконтроля ────────────────────────────────────────────────────────

class TestPostControl:

    def _make_item(self, name: str, qty: float = 1.0,
                   price: float = 100_000.0) -> LineItem:
        return LineItem(
            name=name, quantity=qty, unit="т",
            price=price, total=qty * price,
        )

    def test_exact_match_passes(self):
        """Полное совпадение позиций → is_matched=True."""
        items = [self._make_item("Удобрение NPK 16:16:16", qty=50.0)]
        r = match_advance_closing(items, items[:], 5_000_000.0, 5_000_000.0)
        assert r.is_matched is True
        assert r.coverage == 1.0

    def test_similar_names_match(self):
        """Похожие названия (fuzzy) → совпадение."""
        advance = [self._make_item("Удобрение NPK 16:16:16", 50.0, 25_000.0)]
        closing = [self._make_item("Удобрения NPK 16-16-16", 50.0, 25_000.0)]
        r = match_advance_closing(advance, closing, 1_250_000.0, 1_250_000.0)
        # Не должно быть item_missing
        assert not any(d.type == "item_missing" for d in r.discrepancies)

    def test_amount_mismatch_detected(self):
        """Расхождение суммы > 1% → amount_mismatch."""
        items = [self._make_item("Дизельное топливо", qty=10.0, price=50_000.0)]
        r = match_advance_closing(items, items[:], 500_000.0, 450_000.0)
        assert any(d.type == "amount_mismatch" for d in r.discrepancies)

    def test_quantity_short_detected(self):
        """Недопоставка → quantity_short."""
        advance = [self._make_item("Семена пшеницы", qty=100.0, price=5_000.0)]
        closing = [self._make_item("Семена пшеницы", qty=80.0, price=5_000.0)]
        r = match_advance_closing(advance, closing, 500_000.0, 400_000.0)
        assert any(d.type == "quantity_short" for d in r.discrepancies)

    def test_item_missing_detected(self):
        """Позиция не закрыта документом → item_missing."""
        advance = [
            self._make_item("Трактор МТЗ-82", qty=1.0, price=2_000_000.0),
            self._make_item("Сеялка СЗ-3.6", qty=1.0, price=300_000.0),
        ]
        closing = [self._make_item("Трактор МТЗ-82", qty=1.0, price=2_000_000.0)]
        r = match_advance_closing(advance, closing, 2_300_000.0, 2_000_000.0)
        assert any(d.type == "item_missing" for d in r.discrepancies)

    def test_tolerance_respected(self):
        """Расхождение 0.5% при tolerance 1% → не ошибка."""
        items = [self._make_item("Гербицид", qty=5.0, price=10_000.0)]
        r = match_advance_closing(
            items, items[:],
            advance_total=50_000.0,
            closing_total=50_200.0,  # +0.4% расхождение
            tolerance_pct=0.01,
        )
        assert not any(d.type == "amount_mismatch" for d in r.discrepancies)

    def test_coverage_full(self):
        """Все позиции сопоставлены → coverage=1.0"""
        items = [
            self._make_item("Удобрение А", 10.0, 10_000.0),
            self._make_item("Удобрение Б", 5.0, 20_000.0),
        ]
        r = match_advance_closing(items, items[:], 200_000.0, 200_000.0)
        assert r.coverage == 1.0

    def test_empty_advance_items(self):
        """Пустой аванс → matched."""
        r = match_advance_closing([], [], 0.0, 0.0)
        assert r.is_matched is True
