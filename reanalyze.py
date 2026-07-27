"""
reanalyze.py

Повторный глубокий анализ уже существующего в базе видео — с обновлённым,
более детальным промптом. Транскрипт достаётся заново (бесплатно), Groq
НЕ вызывается повторно (категория уже известна из базы), платится только
один новый вызов Claude. Обновляет запись в SQLite и Chroma — не создаёт
дубликат.
"""
from dotenv import load_dotenv
load_dotenv()

import json
import sqlite3

from youtube_transcript import get_transcript, TranscriptError
from deep_analysis import deep_analyze, DeepAnalysisError
from storage import DB_PATH, CHROMA_PATH, get_record, _get_chroma_collection, _build_search_text
from view_record import list_records

# Тот же лимит, что и в process_video.py — сохраняем предсказуемую стоимость.
CLAUDE_INPUT_LIMIT = 20000


def reanalyze_video(video_id: str, db_path: str = DB_PATH, chroma_path: str = CHROMA_PATH) -> None:
    record = get_record(video_id, db_path)

    if record is None:
        print(f"Видео {video_id} не найдено в базе.")
        return

    print(f"Повторный анализ: {record['url']} (категория: {record['category']})")

    print("Получаю транскрипт заново...")
    try:
        transcript = get_transcript(record["url"])
    except TranscriptError as e:
        print(f"Остановка: не удалось получить транскрипт: {e}")
        return

    transcript_for_claude = transcript[:CLAUDE_INPUT_LIMIT]

    print("Запускаю обновлённый глубокий анализ (Claude)...")
    try:
        new_deep_analysis = deep_analyze(transcript_for_claude, category=record["category"])
    except DeepAnalysisError as e:
        print(f"Остановка: ошибка Claude: {e}")
        return

    # Обновляем SQLite
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE videos SET deep_analysis = ? WHERE video_id = ?",
            (json.dumps(new_deep_analysis, ensure_ascii=False), video_id),
        )

    # Обновляем Chroma — пересобираем текст для поиска с новым deep_analysis
    record["deep_analysis"] = new_deep_analysis
    updated_search_text = _build_search_text(record)

    collection = _get_chroma_collection(chroma_path)
    collection.update(
        ids=[video_id],
        documents=[updated_search_text],
    )

    print("Готово: запись обновлена в SQLite и Chroma.")
    print("\nНовый глубокий анализ:")
    print(json.dumps(new_deep_analysis, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    records = list_records()
    if not records:
        print("В базе пока нет ни одного видео.")
    else:
        print("Видео в базе:\n")
        for i, r in enumerate(records, start=1):
            short_summary = r["summary"][:80] + ("..." if len(r["summary"]) > 80 else "")
            print(f"{i}. [{r['category']}] {short_summary}  (video_id={r['video_id']})")

        choice = input("\nВведи номер видео для повторного анализа: ").strip()
        if not choice.isdigit() or not (1 <= int(choice) <= len(records)):
            print("Некорректный номер.")
        else:
            selected = records[int(choice) - 1]
            reanalyze_video(selected["video_id"])