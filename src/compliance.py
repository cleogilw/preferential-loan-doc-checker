"""
compliance.py — Проверка пакета документов на соответствие льготной программе.

Часть 3 тестового задания Data Scientist.
Использует LLM (LangChain) при наличии API-ключа, иначе fallback на keyword matching.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional

from .extractor import extract
from .fallback import check_subject_fallback

logger = logging.getLogger(__name__)


class Program(str, Enum):
    """Тип льготной программы."""

    FEDERAL = "federal"    # Программа 1528 (сельхоз)
    REGIONAL = "regional"  # Областная программа


class CheckStatus(str, Enum):
    """Статус проверки пакета документов."""

    APPROVED = "approved"            # Можно заявлять в банк
    REJECTED = "rejected"            # Нельзя заявлять в банк
    MANUAL_REVIEW = "manual_review"  # Требуется ручная проверка


@dataclass
class Issue:
    """Одно нарушение или предупреждение."""

    level: Literal["error", "warning"]
    code: str    # Машиночитаемый код: MISSING_SPEC, EXPIRED_DATE, ...
    message: str  # Человекочитаемое объяснение на русском


@dataclass
class ComplianceResult:
    """Полный результат проверки пакета документов."""

    status: CheckStatus
    confidence: float
    reason: str                    # 1–3 предложения: основная причина вывода
    issues: list[Issue] = field(default_factory=list)
    subject_ok: bool = True        # Предмет оплаты соответствует программе?
    subject_reason: str = ""       # Объяснение по предмету


# Обязательные типы документов по программам
_REQUIRED_DOCS: dict[Program, list[str]] = {
    Program.FEDERAL: ["contract", "specification", "invoice", "act_upd"],
    Program.REGIONAL: ["contract", "invoice", "act_upd"],
}

_DOC_NAMES_RU: dict[str, str] = {
    "contract": "договор",
    "specification": "спецификация",
    "invoice": "счёт",
    "act_upd": "акт / УПД",
    "closing": "закрывающий документ",
}


def _check_completeness(
    docs: dict[str, str],
    program: Program,
) -> list[Issue]:
    """Проверяет наличие всех обязательных документов."""
    issues: list[Issue] = []
    required = _REQUIRED_DOCS[program]
    for doc_type in required:
        if doc_type not in docs or not docs[doc_type].strip():
            name_ru = _DOC_NAMES_RU.get(doc_type, doc_type)
            code = f"MISSING_{doc_type.upper()}"
            issues.append(Issue(
                level="error",
                code=code,
                message=f"Отсутствует обязательный документ: {name_ru}",
            ))
    return issues


def _check_amount_consistency(docs: dict[str, str]) -> list[Issue]:
    """
    Проверяет совпадение суммы между договором и счётом/спецификацией.
    Допустимое расхождение: 1%.
    """
    issues: list[Issue] = []
    amounts: dict[str, float] = {}

    for doc_type in ("contract", "invoice", "specification"):
        if doc_type in docs:
            result = extract(docs[doc_type])
            if result.amount.value is not None and result.amount.confidence > 0.6:
                amounts[doc_type] = float(result.amount.value)

    if "contract" in amounts and "invoice" in amounts:
        contract_a = amounts["contract"]
        invoice_a = amounts["invoice"]
        if contract_a > 0:
            diff_pct = abs(contract_a - invoice_a) / contract_a
            if diff_pct > 0.01:
                issues.append(Issue(
                    level="error",
                    code="AMOUNT_MISMATCH",
                    message=(
                        f"Сумма счёта ({invoice_a:,.0f} ₽) не совпадает "
                        f"с суммой договора ({contract_a:,.0f} ₽), "
                        f"расхождение {diff_pct:.1%}"
                    ),
                ))
    return issues


def _check_contractor_consistency(docs: dict[str, str]) -> list[Issue]:
    """Проверяет совпадение контрагента между документами."""
    issues: list[Issue] = []
    contractors: dict[str, str] = {}

    for doc_type in ("contract", "invoice"):
        if doc_type in docs:
            result = extract(docs[doc_type])
            if result.contractor.value and result.contractor.confidence > 0.7:
                contractors[doc_type] = str(result.contractor.value).lower()

    if len(contractors) >= 2:
        vals = list(contractors.values())
        # Простая проверка: общие слова (≥ 2 слова совпадают)
        words_sets = [set(v.split()) for v in vals]
        common = words_sets[0].intersection(*words_sets[1:])
        if len(common) < 2:
            issues.append(Issue(
                level="error",
                code="CONTRACTOR_MISMATCH",
                message=(
                    "Наименование контрагента расходится между документами: "
                    + "; ".join(f"{k}: '{v}'" for k, v in contractors.items())
                ),
            ))
    return issues


def _check_subject_llm(subject: str) -> tuple[bool, float, str]:
    """
    Проверяет предмет оплаты через LLM (LangChain).
    При ошибке автоматически переключается на fallback.
    """
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("GIGACHAT_API_KEY")
    if not api_key:
        logger.info("LLM API key not found, using keyword fallback")
        return check_subject_fallback(subject)

    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage, SystemMessage

        from .prompts import build_subject_check_prompt

        llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.0,
            max_tokens=200,
            api_key=api_key,
        )
        messages_raw = build_subject_check_prompt(subject)
        lc_messages = []
        for msg in messages_raw:
            if msg["role"] == "system":
                lc_messages.append(SystemMessage(content=msg["content"]))
            else:
                lc_messages.append(HumanMessage(content=msg["content"]))

        response = llm.invoke(lc_messages)
        data = json.loads(response.content)
        return (
            bool(data["matches"]),
            float(data["confidence"]),
            str(data["reason"]),
        )
    except Exception as exc:
        logger.warning("LLM call failed (%s), using keyword fallback", exc)
        return check_subject_fallback(subject)


def check_compliance(
    docs: dict[str, str],
    program: Program,
) -> ComplianceResult:
    """
    Проверяет пакет документов на соответствие льготной программе.

    Args:
        docs: Словарь {doc_type: text}, где doc_type один из:
              'contract', 'specification', 'invoice', 'act_upd', 'closing'.
        program: Программа льготного кредитования (federal / regional).

    Returns:
        ComplianceResult со статусом, нарушениями и объяснением.
        При confidence < 0.6 возвращает MANUAL_REVIEW.

    Example:
        >>> docs = {"contract": "...", "invoice": "...", "act_upd": "..."}
        >>> r = check_compliance(docs, Program.REGIONAL)
        >>> r.status
        <CheckStatus.APPROVED: 'approved'>
    """
    all_issues: list[Issue] = []

    # 1. Проверка комплектности
    all_issues.extend(_check_completeness(docs, program))

    # 2. Совпадение сумм
    all_issues.extend(_check_amount_consistency(docs))

    # 3. Совпадение контрагента
    all_issues.extend(_check_contractor_consistency(docs))

    # 4. Проверка предмета оплаты (только для federal)
    subject_ok = True
    subject_reason = "Проверка предмета оплаты не требуется для областной программы"
    subject_confidence = 1.0

    if program == Program.FEDERAL:
        subject_text = ""
        # Берём предмет из договора или спецификации
        for doc_type in ("contract", "specification", "invoice"):
            if doc_type in docs:
                res = extract(docs[doc_type])
                if res.subject.value:
                    subject_text = str(res.subject.value)
                    break

        if subject_text:
            subject_ok, subject_confidence, subject_reason = _check_subject_llm(subject_text)
            if not subject_ok:
                all_issues.append(Issue(
                    level="error",
                    code="SUBJECT_NOT_ELIGIBLE",
                    message=f"Предмет оплаты не соответствует условиям программы: {subject_reason}",
                ))
        else:
            subject_ok = False
            subject_confidence = 0.5
            subject_reason = "Не удалось извлечь предмет оплаты из документов"
            all_issues.append(Issue(
                level="warning",
                code="SUBJECT_UNDETECTED",
                message="Предмет оплаты не найден в документах — требуется ручная проверка",
            ))

    # 5. Определяем итоговую уверенность и статус
    errors = [i for i in all_issues if i.level == "error"]

    # Уверенность снижается при нехватке документов
    doc_coverage = len(docs) / max(len(_REQUIRED_DOCS[program]), 1)
    overall_confidence = min(subject_confidence, 0.7 + doc_coverage * 0.3)

    if errors:
        status = CheckStatus.REJECTED
        reason = "; ".join(i.message for i in errors[:2]) + "."
    elif overall_confidence < 0.6:
        status = CheckStatus.MANUAL_REVIEW
        reason = (
            "Уверенность проверки недостаточна для однозначного вывода. "
            "Требуется ручная проверка специалистом."
        )
    else:
        status = CheckStatus.APPROVED
        reason = (
            f"Пакет документов соответствует требованиям "
            f"{'федеральной' if program == Program.FEDERAL else 'областной'} программы."
        )

    return ComplianceResult(
        status=status,
        confidence=overall_confidence,
        reason=reason,
        issues=all_issues,
        subject_ok=subject_ok,
        subject_reason=subject_reason,
    )
