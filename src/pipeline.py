"""
pipeline.py — Полный пайплайн проверки пакета документов.

Часть 5 тестового задания Data Scientist.
Оркестрирует: классификацию → извлечение → проверку → постконтроль → отчёт.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Optional

from .classifier import classify
from .compliance import ComplianceResult, Program, check_compliance
from .extractor import extract
from .post_control import LineItem, PostControlResult, match_advance_closing


def run_pipeline(
    files: list[tuple[str, str]],
    program: Program,
) -> dict:
    """
    Запускает полный пайплайн проверки пакета документов.

    Шаги:
      1. Классификация каждого файла → определение типа
      2. Извлечение ключевых полей из каждого документа
      3. Проверка комплектности и соответствия программе
      4. Постконтроль (если есть закрывающий документ)
      5. Формирование итогового JSON-отчёта

    Args:
        files: Список (filename, text) — пары имя файла / текст документа.
        program: Программа льготного кредитования.

    Returns:
        Словарь-отчёт в формате, совместимом с API бэкенда.

    Example:
        >>> files = [("договор.txt", "ДОГОВОР поставки..."), ("счёт.txt", "Счёт №1...")]
        >>> result = run_pipeline(files, Program.REGIONAL)
        >>> result["status"]
        'approved'
    """
    start_ms = time.monotonic()
    check_id = str(uuid.uuid4())

    # ── Шаг 1–2: классификация + извлечение ──────────────────────────────────
    classified_docs: dict[str, str] = {}     # {doc_type: text}
    document_records: list[dict] = []
    unknown_files: list[str] = []
    extracted_fields: dict = {}              # Общие извлечённые поля

    for filename, text in files:
        cl_result = classify(text)
        size_kb = len(text.encode("utf-8")) // 1024

        doc_record = {
            "filename": filename,
            "detected_type": cl_result.doc_type,
            "confidence": round(cl_result.confidence, 3),
            "size_kb": size_kb,
        }
        document_records.append(doc_record)

        if cl_result.doc_type == "unknown":
            unknown_files.append(filename)
        else:
            classified_docs[cl_result.doc_type] = text

        # Извлекаем поля из каждого документа
        ex = extract(text)
        for field_name in ("amount", "date", "inn", "contractor", "subject"):
            fr = getattr(ex, field_name)
            if fr.value is not None and fr.confidence > 0.6:
                if field_name not in extracted_fields:
                    extracted_fields[field_name] = fr.value

    # ── Шаг 3: проверка соответствия ─────────────────────────────────────────
    compliance: ComplianceResult = check_compliance(classified_docs, program)

    # ── Шаг 4: постконтроль (если есть закрывающий документ) ─────────────────
    post_control_result: Optional[dict] = None
    if "closing" in classified_docs and "invoice" in classified_docs:
        # Для демонстрации — создаём dummy LineItems из сумм
        invoice_ex = extract(classified_docs["invoice"])
        closing_ex = extract(classified_docs["closing"])

        inv_amount = float(invoice_ex.amount.value or 0)
        clos_amount = float(closing_ex.amount.value or 0)

        if inv_amount > 0:
            advance_items = [LineItem(
                name=str(extracted_fields.get("subject", "Товар")),
                quantity=1.0,
                unit="шт.",
                price=inv_amount,
                total=inv_amount,
            )]
            closing_items = [LineItem(
                name=str(extracted_fields.get("subject", "Товар")),
                quantity=1.0,
                unit="шт.",
                price=clos_amount,
                total=clos_amount,
            )]
            pc: PostControlResult = match_advance_closing(
                advance_items, closing_items, inv_amount, clos_amount
            )
            post_control_result = {
                "is_matched": pc.is_matched,
                "coverage": round(pc.coverage, 2),
                "discrepancies": [
                    {
                        "type": d.type,
                        "details": d.details,
                        "delta": d.delta,
                    }
                    for d in pc.discrepancies
                ],
                "summary": pc.summary,
            }

    # ── Шаг 5: сборка итогового отчёта ───────────────────────────────────────
    # Добавляем warnings за нераспознанные файлы
    issues_out = [
        {"level": i.level, "code": i.code, "message": i.message}
        for i in compliance.issues
    ]
    for fname in unknown_files:
        issues_out.append({
            "level": "warning",
            "code": "UNKNOWN_DOC",
            "message": f"Не удалось определить тип документа: «{fname}»",
        })

    pipeline_ms = int((time.monotonic() - start_ms) * 1000)

    status_labels = {
        "approved": "Можно заявлять в банк",
        "rejected": "Нельзя заявлять в банк",
        "manual_review": "Требуется ручная проверка",
    }

    return {
        "check_id": check_id,
        "status": compliance.status.value,
        "status_label": status_labels[compliance.status.value],
        "confidence": round(compliance.confidence, 3),
        "reason": compliance.reason,
        "issues": issues_out,
        "documents": document_records,
        "extracted": {
            "contractor": extracted_fields.get("contractor"),
            "amount": extracted_fields.get("amount"),
            "date": extracted_fields.get("date"),
            "subject": extracted_fields.get("subject"),
        },
        "post_control": post_control_result,
        "pipeline_ms": pipeline_ms,
        "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
