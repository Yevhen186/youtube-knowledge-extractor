"""
view_record.py

Просмотрщик базы знаний: показывает список всех видео и полную запись
(summary, key_points, tools_mentioned, deep_analysis) одного видео —
в читаемом текстовом виде, готовом для копирования в чат с Claude.ai
для бесплатного обсуждения (без вызова API).
"""

import json
import sqlite3

from storage import DB_PATH


def list_records(db_path: str = DB_PATH) -> list[dict]:
    """Возвращает краткий список всех видео (для нумерованного меню)."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT video_id, url, category, summary, created_at FROM videos ORDER BY created_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def get_full_record(video_id: str, db_path: str = DB_PATH) -> dict | None:
    """Достаёт полную запись по video_id, с распарсенными JSON-полями."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()

    if row is None:
        return None

    record = dict(row)
    record["key_points"] = json.loads(record["key_points"] or "[]")
    record["tools_mentioned"] = json.loads(record["tools_mentioned"] or "[]")
    record["deep_analysis"] = json.loads(record["deep_analysis"] or "{}")
    return record


def format_record_for_copy(record: dict) -> str:
    """Форматирует полную запись читаемым текстом — готово для вставки в чат."""
    lines = []
    lines.append(f"Видео: {record['url']}")
    lines.append(f"Категория: {record['category']}")
    lines.append("")
    lines.append(f"Summary: {record['summary']}")
    lines.append("")

    if record["key_points"]:
        lines.append("Ключевые тезисы:")
        for point in record["key_points"]:
            lines.append(f"  - {point}")
        lines.append("")

    if record["tools_mentioned"]:
        lines.append(f"Упомянутые инструменты: {', '.join(record['tools_mentioned'])}")
        lines.append("")

    if record["deep_analysis"]:
        lines.append("Глубокий анализ:")
        for key, value in record["deep_analysis"].items():
            if isinstance(value, list):
                lines.append(f"  {key}:")
                for item in value:
                    lines.append(f"    - {item}")
            else:
                lines.append(f"  {key}: {value}")

    return "\n".join(lines)


if __name__ == "__main__":
    records = list_records()

    if not records:
        print("В базе пока нет ни одного видео.")
    else:
        print(f"Всего видео в базе: {len(records)}\n")
        for i, r in enumerate(records, start=1):
            short_summary = r["summary"][:80] + ("..." if len(r["summary"]) > 80 else "")
            print(f"{i}. [{r['category']}] {short_summary}")

        choice = input("\nВведи номер видео, чтобы показать полную запись: ").strip()

        if not choice.isdigit() or not (1 <= int(choice) <= len(records)):
            print("Некорректный номер.")
        else:
            selected = records[int(choice) - 1]
            full_record = get_full_record(selected["video_id"])
            print("\n" + "=" * 60)
            print(format_record_for_copy(full_record))
            print("=" * 60)