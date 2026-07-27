"""
search.py

Модуль 4 (калибровочная версия): семантический поиск по базе знаний.
Пока БЕЗ порога отсечения — показывает сырые score, чтобы на реальных
данных подобрать порог релевантности перед финальной версией.
"""

import json
import sqlite3

from storage import _get_chroma_collection, DB_PATH, CHROMA_PATH


def _get_record_from_sqlite(video_id: str, db_path: str = DB_PATH) -> dict | None:
    """Достаёт полную запись о видео из SQLite по video_id."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()

    if row is None:
        return None

    return dict(row)


def search_knowledge(query: str, top_k: int = 3, max_score: float = 0.9) -> list[dict]:
    """
    Ищет top_k ближайших по смыслу видео для данного запроса.

    На малой и тематически однородной базе (мало видео, все — обучающий
    YouTube-контент) точный порог релевантности недостижим: даже совсем
    нерелевантный запрос иногда получает score близкий к релевантным
    результатам (проверено на реальных данных). Поэтому вместо жёсткого
    отсечения используется мягкий "потолок абсурда" (max_score) — отсекает
    только случаи, когда вообще ничего похожего нет (например, почти
    пустая база). Score всегда возвращается вместе с результатом, чтобы
    было видно, насколько система уверена, а не скрывать это за порогом,
    точность которого пока не подтверждена.
    """
    query = query.strip()
    if not query:
        return []

    collection = _get_chroma_collection(CHROMA_PATH)
    results = collection.query(query_texts=[query], n_results=top_k)

    video_ids = results["ids"][0]
    distances = results["distances"][0]

    found = []
    for video_id, score in zip(video_ids, distances):
        if score > max_score:
            continue  # совсем не похоже — не показываем даже в топ-3

        record = _get_record_from_sqlite(video_id)
        if record is None:
            # Запись есть в Chroma, но пропала из SQLite — рассинхрон баз.
            # Пропускаем и печатаем предупреждение, не падаем.
            print(f"  [предупреждение] {video_id} есть в Chroma, но не найден в SQLite")
            continue
        record["score"] = score
        found.append(record)

    return found


if __name__ == "__main__":
    test_query = input("Введи поисковый запрос: ").strip()
    results = search_knowledge(test_query)

    if not results:
        print("Ничего не найдено.")
    else:
        print(f"\nНайдено {len(results)} результатов:\n")
        for r in results:
            print(f"score={r['score']:.4f}  category={r['category']}  video_id={r['video_id']}")
            print(f"  summary: {r['summary']}")
            print()