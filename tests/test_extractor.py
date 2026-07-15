"""
Тесты для модуля извлечения данных (extractor.py).
Запуск: pytest tests/test_extractor.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.extractor import extract


# ── Тесты сумм ────────────────────────────────────────────────────────────────

class TestAmountExtraction:

    def test_amount_ru_format(self):
        """Формат: 1 250 000,00 руб."""
        r = extract("Сумма: 1 250 000,00 руб.")
        assert r.amount.value == 1_250_000.0
        assert r.amount.confidence > 0.7

    def test_amount_ruble_symbol(self):
        """Формат: 1250000.00 ₽"""
        r = extract("К оплате: 1250000.00 ₽")
        assert r.amount.value == 1_250_000.0

    def test_amount_western_format(self):
        """Формат: 1,250,000.00 RUB"""
        r = extract("Total: 1,250,000.00 RUB")
        assert r.amount.value == 1_250_000.0

    def test_amount_mln_short(self):
        """Формат: 1.25 млн руб."""
        r = extract("Стоимость работ: 1.25 млн руб.")
        assert r.amount.value == 1_250_000.0

    def test_amount_words_match(self):
        """Сумма цифрами и прописью совпадают → confidence высокая."""
        r = extract(
            'ООО "ТехАгро", ИНН 7701234567, '
            "сумма 950 000 (девятьсот пятьдесят тысяч) рублей"
        )
        assert r.amount.value == 950_000.0
        assert r.amount.confidence > 0.7

    def test_amount_none_when_absent(self):
        """Нет суммы → value=None, confidence=0.0"""
        r = extract("без цифр в тексте совсем")
        assert r.amount.value is None
        assert r.amount.confidence == 0.0


# ── Тесты дат ─────────────────────────────────────────────────────────────────

class TestDateExtraction:

    def test_date_dd_mm_yyyy(self):
        """Формат DD.MM.YYYY"""
        r = extract("Дата: 01.03.2025")
        assert r.date.value == "2025-03-01"

    def test_date_russian_text(self):
        """Формат: 1 марта 2025 г."""
        r = extract("договор от 1 марта 2025 г.")
        assert r.date.value == "2025-03-01"

    def test_date_iso(self):
        """Формат ISO 8601"""
        r = extract("Дата создания: 2025-03-01")
        assert r.date.value == "2025-03-01"

    def test_date_february(self):
        """Другой месяц"""
        r = extract("дата заключения: 15 февраля 2025 года")
        assert r.date.value == "2025-02-15"

    def test_date_none_when_absent(self):
        r = extract("Документ без даты")
        assert r.date.value is None


# ── Тесты ИНН ─────────────────────────────────────────────────────────────────

class TestInnExtraction:

    def test_inn_10_digits(self):
        r = extract("ИНН 7701234567")
        assert r.inn.value == "7701234567"
        assert r.inn.confidence > 0.8

    def test_inn_12_digits(self):
        r = extract("ИНН: 770123456789")
        assert r.inn.value == "770123456789"

    def test_inn_none_when_absent(self):
        r = extract("Текст без ИНН")
        assert r.inn.value is None


# ── Тесты контрагента ─────────────────────────────────────────────────────────

class TestContractorExtraction:

    def test_contractor_ooo_guillemets(self):
        r = extract('Поставщик: ООО «ТехАгро», ИНН 7701234567')
        assert r.contractor.value is not None
        assert "ТехАгро" in str(r.contractor.value)

    def test_contractor_ooo_quotes(self):
        r = extract('ООО "АгроПром" заключило договор')
        assert r.contractor.value is not None

    def test_contractor_from_combined(self):
        r = extract(
            'ООО "ТехАгро", ИНН 7701234567, '
            "сумма 950 000 (девятьсот тысяч) рублей"
        )
        assert r.contractor.value is not None
        assert r.inn.value == "7701234567"


# ── Тесты предмета оплаты ─────────────────────────────────────────────────────

class TestSubjectExtraction:

    def test_subject_from_contract(self):
        r = extract(
            "Предмет договора: Поставка минеральных удобрений NPK 16:16:16 "
            "в количестве 50 тонн."
        )
        assert r.subject.value is not None
        assert "удобрени" in str(r.subject.value).lower()

    def test_subject_invoice(self):
        r = extract("Наименование товара: Дизельное топливо ДТ-Л ГОСТ 32511-2013")
        assert r.subject.value is not None


# ── Тесты срока оплаты ────────────────────────────────────────────────────────

class TestPaymentTermExtraction:

    def test_payment_term_days(self):
        r = extract("Оплата в течение 30 календарных дней с даты отгрузки.")
        assert r.payment_term.value is not None
        assert "30" in str(r.payment_term.value)

    def test_payment_term_date(self):
        r = extract("Срок оплаты: 31.03.2025")
        assert r.payment_term.value is not None
