"""
Тесты для модуля классификации документов (classifier.py).
Запуск: pytest tests/test_classifier.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.classifier import classify, DEFAULT_THRESHOLD


class TestClassifier:

    def test_invoice_classification(self):
        """Счёт на оплату должен определяться как invoice."""
        r = classify(
            "Счёт на оплату №12 от 01.03.2025 "
            "Получатель: ООО ТехАгро ИНН 770123... "
            "Расчётный счёт 40702810... К оплате: 950 000 руб."
        )
        assert r.doc_type == "invoice"
        assert r.confidence > 0.5

    def test_contract_classification(self):
        """Договор поставки должен определяться как contract."""
        r = classify(
            "ДОГОВОР поставки № 47/2024 г. Москва 15 января 2024 г. "
            "Поставщик обязуется поставить товар. Покупатель обязуется оплатить. "
            "Предмет договора: поставка минеральных удобрений. "
            "Стороны договорились о следующем."
        )
        assert r.doc_type == "contract"
        assert r.confidence > 0.5

    def test_specification_classification(self):
        """Спецификация должна определяться как specification."""
        r = classify(
            "Спецификация №1 к договору №47/2024. "
            "Наименование товара | Ед.изм | Количество | Цена за единицу | Стоимость. "
            "NPK 16:16:16 | т | 50 | 25 000 | 1 250 000."
        )
        assert r.doc_type == "specification"

    def test_act_upd_classification(self):
        """УПД должен определяться как act_upd."""
        r = classify(
            "УНИВЕРСАЛЬНЫЙ ПЕРЕДАТОЧНЫЙ ДОКУМЕНТ (УПД) №15. "
            "Грузоотправитель: ООО ТехАгро. Грузополучатель: КФХ Иванов. "
            "Товар передан, услуги оказаны. Подпись. Печать."
        )
        assert r.doc_type == "act_upd"

    def test_unknown_for_ambiguous_text(self):
        """Неоднозначный текст — должен вернуть unknown или низкую уверенность."""
        r = classify("Документ о передаче материальных ценностей")
        assert r.doc_type == "unknown" or r.confidence < 0.6

    def test_top2_gap_below_threshold_returns_unknown(self):
        """Если разрыв между 1-м и 2-м скором < threshold → unknown."""
        # Текст с одинаково сильными сигналами двух типов
        r = classify(
            "Договор поставки. Счёт на оплату. Стороны. К оплате.",
            threshold=0.5,  # высокий порог — почти всё unknown
        )
        assert r.doc_type == "unknown"

    def test_confidence_range(self):
        """Уверенность всегда в диапазоне [0, 1]."""
        texts = [
            "Счёт на оплату №1",
            "Договор поставки",
            "Спецификация №1",
            "Непонятный текст xyz",
        ]
        for text in texts:
            r = classify(text)
            assert 0.0 <= r.confidence <= 1.0, f"confidence out of range for: {text}"

    def test_top2_gap_nonnegative(self):
        """top2_gap всегда >= 0."""
        r = classify("Счёт на оплату №1 ИНН 770")
        assert r.top2_gap >= 0.0

    def test_explanation_not_empty(self):
        """Объяснение никогда не пустое."""
        r = classify("Договор аренды")
        assert len(r.explanation) > 10
