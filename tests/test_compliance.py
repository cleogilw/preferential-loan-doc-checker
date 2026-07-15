"""
Тесты для модуля проверки соответствия (compliance.py).
Запуск: pytest tests/test_compliance.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.compliance import check_compliance, Program, CheckStatus


# Заглушки текстов документов
CONTRACT_AGRO = (
    'ДОГОВОР поставки № 1/2025. Поставщик: ООО "АгроХим", ИНН 7701234567. '
    "Предмет договора: Поставка минеральных удобрений NPK 16:16:16. "
    "Сумма: 1 250 000,00 руб. Срок оплаты: 30.03.2025."
)
SPEC_AGRO = (
    "Спецификация №1 к договору №1/2025. "
    "NPK 16:16:16 | т | 50 | 25 000 | 1 250 000 руб."
)
INVOICE_AGRO = (
    'Счёт на оплату №15 от 01.03.2025. Получатель: ООО "АгроХим". '
    "Расчётный счёт 40702810... К оплате: 1 250 000,00 ₽."
)
ACT_UPD_AGRO = (
    "УПД №15 от 15.03.2025. Товар передан. Подпись. Печать. "
    "Грузополучатель: КФХ Петров. Стоимость: 1 250 000 руб."
)

CONTRACT_OFFICE = (
    'ДОГОВОР аренды офиса № 2/2025. ООО "Офис+". '
    "Предмет договора: аренда офисного помещения 200 кв.м. "
    "Сумма: 100 000,00 руб."
)
INVOICE_OFFICE = (
    "Счёт на оплату №3 от 01.03.2025. К оплате: 100 000,00 ₽."
)
ACT_OFFICE = (
    "Акт выполненных работ №3. Услуги оказаны. Подпись."
)


class TestFederalProgram:

    def test_full_package_approved(self):
        """Полный пакет federal → approved."""
        docs = {
            "contract": CONTRACT_AGRO,
            "specification": SPEC_AGRO,
            "invoice": INVOICE_AGRO,
            "act_upd": ACT_UPD_AGRO,
        }
        r = check_compliance(docs, Program.FEDERAL)
        assert r.status == CheckStatus.APPROVED

    def test_missing_specification_rejected(self):
        """Отсутствует спецификация → rejected + MISSING_SPECIFICATION."""
        docs = {
            "contract": CONTRACT_AGRO,
            "invoice": INVOICE_AGRO,
            "act_upd": ACT_UPD_AGRO,
        }
        r = check_compliance(docs, Program.FEDERAL)
        assert r.status == CheckStatus.REJECTED
        assert any(i.code == "MISSING_SPECIFICATION" for i in r.issues)

    def test_missing_contract_rejected(self):
        """Отсутствует договор → rejected."""
        docs = {
            "specification": SPEC_AGRO,
            "invoice": INVOICE_AGRO,
            "act_upd": ACT_UPD_AGRO,
        }
        r = check_compliance(docs, Program.FEDERAL)
        assert r.status == CheckStatus.REJECTED
        assert any("contract" in i.code.lower() for i in r.issues)

    def test_non_agro_subject_rejected(self):
        """Несельхоз предмет для federal → rejected."""
        docs = {
            "contract": CONTRACT_OFFICE,
            "specification": SPEC_AGRO,
            "invoice": INVOICE_OFFICE,
            "act_upd": ACT_OFFICE,
        }
        r = check_compliance(docs, Program.FEDERAL)
        # Предмет — аренда офиса, должно быть rejected или manual_review
        assert r.status in (CheckStatus.REJECTED, CheckStatus.MANUAL_REVIEW)

    def test_amount_mismatch_rejected(self):
        """Расхождение суммы между договором и счётом → rejected."""
        invoice_mismatch = (
            'Счёт на оплату №15 от 01.03.2025. Получатель: ООО "АгроХим". '
            "К оплате: 950 000,00 ₽."  # 950k vs 1.25M в договоре
        )
        docs = {
            "contract": CONTRACT_AGRO,
            "specification": SPEC_AGRO,
            "invoice": invoice_mismatch,
            "act_upd": ACT_UPD_AGRO,
        }
        r = check_compliance(docs, Program.FEDERAL)
        assert any(i.code == "AMOUNT_MISMATCH" for i in r.issues)


class TestRegionalProgram:

    def test_regional_without_spec_approved(self):
        """Regional — спецификация не обязательна → approved."""
        docs = {
            "contract": CONTRACT_AGRO,
            "invoice": INVOICE_AGRO,
            "act_upd": ACT_UPD_AGRO,
        }
        r = check_compliance(docs, Program.REGIONAL)
        assert r.status == CheckStatus.APPROVED

    def test_regional_missing_invoice_rejected(self):
        """Regional без счёта → rejected."""
        docs = {
            "contract": CONTRACT_AGRO,
            "act_upd": ACT_UPD_AGRO,
        }
        r = check_compliance(docs, Program.REGIONAL)
        assert r.status == CheckStatus.REJECTED

    def test_regional_empty_docs_rejected(self):
        """Пустой пакет → rejected."""
        r = check_compliance({}, Program.REGIONAL)
        assert r.status == CheckStatus.REJECTED
        assert len(r.issues) >= 3  # все обязательные документы отсутствуют


class TestConfidenceAndManualReview:

    def test_status_values_are_valid(self):
        """Статус всегда один из допустимых значений."""
        docs = {"contract": CONTRACT_AGRO, "invoice": INVOICE_AGRO}
        r = check_compliance(docs, Program.REGIONAL)
        assert r.status in (
            CheckStatus.APPROVED,
            CheckStatus.REJECTED,
            CheckStatus.MANUAL_REVIEW,
        )

    def test_confidence_range(self):
        """Уверенность всегда в диапазоне [0, 1]."""
        docs = {
            "contract": CONTRACT_AGRO,
            "invoice": INVOICE_AGRO,
            "act_upd": ACT_UPD_AGRO,
        }
        r = check_compliance(docs, Program.REGIONAL)
        assert 0.0 <= r.confidence <= 1.0

    def test_reason_not_empty(self):
        """Поле reason всегда заполнено."""
        docs = {"contract": CONTRACT_AGRO}
        r = check_compliance(docs, Program.FEDERAL)
        assert len(r.reason) > 10
