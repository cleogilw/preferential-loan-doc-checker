"""
run_demo.py — Демонстрация полного пайплайна на тестовых документах.
Запуск: python run_demo.py
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from src.compliance import Program
from src.pipeline import run_pipeline


def main() -> None:
    dataset_dir = pathlib.Path("dataset")
    files = [
        (p.name, p.read_text(encoding="utf-8"))
        for p in sorted(dataset_dir.glob("*.txt"))
    ]

    print(f"\n{'='*60}")
    print("AI-агент проверки льготных кредитов — демо-прогон")
    print(f"{'='*60}")
    print(f"Файлов: {len(files)}, программа: FEDERAL\n")

    result = run_pipeline(files, Program.FEDERAL)

    print(f"Статус:     {result['status_label']} ({result['status']})")
    print(f"Уверенность: {result['confidence']:.0%}")
    print(f"Причина:    {result['reason']}")
    print(f"Время:      {result['pipeline_ms']} мс\n")

    print("Документы:")
    for doc in result["documents"]:
        print(f"  {doc['filename']:<30} → {doc['detected_type']:<15} ({doc['confidence']:.0%})")

    print("\nИзвлечённые данные:")
    for k, v in result["extracted"].items():
        if v is not None:
            print(f"  {k:<15}: {v}")

    if result["issues"]:
        print("\nНарушения:")
        for issue in result["issues"]:
            icon = "❌" if issue["level"] == "error" else "⚠️"
            print(f"  {icon} [{issue['code']}] {issue['message']}")

    print(f"\n{'='*60}")
    print("Полный JSON-отчёт:")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
