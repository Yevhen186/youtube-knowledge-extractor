"""
storage.py

Модуль хранения знаний: SQLite (структурированные данные) + Chroma (смысловой поиск).
Работает независимо от LLM-модулей — можно тестировать на любом готовом словаре-записи.

Плюс отдельная "почекальня" (таблица pending_probes) для видео, которые уже
прошли бесплатную пробу (quick_probe), но ещё не получили решение
"Углубить"/"Пропустить" в Telegram-боте. Хранится на диске (не в оперативной
памяти), поэтому переживает перезапуск бота — кнопка остаётся рабочей
сколько угодно долго.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

DB_PATH = "knowledge.db"
CHROMA_PATH = "chroma_data"
COLLECTION_NAME = "video_knowledge"

# Модель эмбеддингов: бесплатная, локальная, понимает ru/uk/en одновременно.
_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


class StorageError(Exception):
    """Ошибка модуля хранения."""


def _ensure_rating_columns(conn: sqlite3.Connection) -> None:
    """
    Миграция: добавляет колонки usefulness_rating и rating_reason в таблицу
    videos, если их там ещё нет (например, база создана до этой версии кода).
    ALTER TABLE ADD COLUMN не трогает уже существующие строки — у старых
    видео эти два поля просто останутся NULL, и это ожидаемо.
    """
    existing_columns = {
        row[1] for row in conn.execute("PRAGMA table_info(videos)").fetchall()
    }

    if "usefulness_rating" not in existing_columns:
        conn.execute("ALTER TABLE videos ADD COLUMN usefulness_rating INTEGER")

    if "rating_reason" not in existing_columns:
        conn.execute("ALTER TABLE videos ADD COLUMN rating_reason TEXT")


def init_db(db_path: str = DB_PATH) -> None:
    """Создаёт таблицы videos и pending_probes, если их ещё нет. Безопасно вызывать много раз."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id TEXT UNIQUE NOT NULL,
                url TEXT NOT NULL,
                category TEXT NOT NULL,
                summary TEXT,
                key_points TEXT,
                tools_mentioned TEXT,
                deep_analysis TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        _ensure_rating_columns(conn)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pending_probes (
                video_id TEXT PRIMARY KEY,
                url TEXT NOT NULL,
                transcript TEXT NOT NULL,
                extraction TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def video_exists(video_id: str, db_path: str = DB_PATH) -> bool:
    """Проверяет, есть ли уже такое видео в базе — защита от дублей."""
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()
    return row is not None


def get_record(video_id: str, db_path: str = DB_PATH) -> dict | None:
    """
    Достаёт полную запись про видео по video_id.
    Возвращает None, если видео нет в базе.
    key_points, tools_mentioned и deep_analysis возвращаются уже
    распакованными (list / list / dict), а не сырым JSON-текстом.

    usefulness_rating и rating_reason могут быть None для видео, сохранённых
    до добавления этих полей — это ожидаемо, не ошибка.
    """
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


def save_pending_probe(probe_result: dict, db_path: str = DB_PATH) -> None:
    """
    Кладёт результат quick_probe() в "почекальню" на диске — до момента,
    когда пользователь нажмёт "Углубить" или "Пропустить" в Telegram.

    Ожидает probe_result с ключами: video_id, url, transcript, extraction (dict).

    Если для этого video_id уже есть запись в почекальне (например, прислали
    ту же ссылку второй раз) — старая запись заменяется новой (INSERT OR REPLACE),
    а не дублируется.
    """
    created_at = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO pending_probes
                (video_id, url, transcript, extraction, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                probe_result["video_id"],
                probe_result["url"],
                probe_result["transcript"],
                json.dumps(probe_result["extraction"], ensure_ascii=False),
                created_at,
            ),
        )


def get_pending_probe(video_id: str, db_path: str = DB_PATH) -> dict | None:
    """
    Достаёт отложенный probe_result по video_id из почекальни.
    Возвращает None, если такой записи нет (уже обработана или никогда не было).

    Возвращаемый dict имеет ту же форму, что и quick_probe(): video_id, url,
    transcript, extraction (уже распакованный из JSON в dict) — то есть его
    можно сразу передавать в deepen_and_save().
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM pending_probes WHERE video_id = ?", (video_id,)
        ).fetchone()

    if row is None:
        return None

    return {
        "video_id": row["video_id"],
        "url": row["url"],
        "transcript": row["transcript"],
        "extraction": json.loads(row["extraction"]),
    }


def delete_pending_probe(video_id: str, db_path: str = DB_PATH) -> None:
    """
    Удаляет запись из почекальни — вызывается после того, как решение принято
    (неважно, "Углубить" или "Пропустить"), чтобы почекальня не росла бесконечно.
    Безопасно вызывать, даже если записи уже нет.
    """
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM pending_probes WHERE video_id = ?", (video_id,))


def _get_chroma_collection(persist_path: str = CHROMA_PATH):
    """Возвращает (создаёт при необходимости) коллекцию Chroma с multilingual-эмбеддингами."""
    client = chromadb.PersistentClient(path=persist_path)
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=_EMBEDDING_MODEL
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME, embedding_function=embedding_fn
    )


def _build_search_text(record: dict) -> str:
    """
    Собирает один текст для смыслового поиска: summary + тезисы + ключевые поля
    deep_analysis. Именно этот текст превращается в embedding.
    """
    parts = [record.get("summary", "")]
    parts.extend(record.get("key_points", []))

    deep = record.get("deep_analysis", {})
    for key in ("strategy_description", "notes"):
        if deep.get(key):
            parts.append(deep[key])
    for key in ("strengths", "weaknesses", "key_insights", "practical_takeaways"):
        if deep.get(key):
            parts.extend(deep[key])

    return " ".join(p for p in parts if p)


def save_knowledge_record(
    record: dict,
    db_path: str = DB_PATH,
    chroma_path: str = CHROMA_PATH,
) -> None:
    """
    Сохраняет запись сразу в SQLite и Chroma.
    Ожидает record с ключами: video_id, url, category, summary,
    key_points (list), tools_mentioned (list), deep_analysis (dict).

    usefulness_rating (int) и rating_reason (str) — опциональные ключи:
    если их нет в record, сохранятся как NULL (используется .get(), а не [key],
    чтобы не ломать старые вызовы, где эти поля ещё не передавались).

    Если Chroma падает после успешной записи в SQLite — откатывает SQLite,
    чтобы не оставлять запись, которую нельзя найти поиском.
    """
    video_id = record["video_id"]

    if video_exists(video_id, db_path):
        raise StorageError(f"Видео {video_id} уже есть в базе знаний.")

    created_at = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO videos
                (video_id, url, category, summary, key_points, tools_mentioned,
                 deep_analysis, usefulness_rating, rating_reason, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                video_id,
                record["url"],
                record["category"],
                record.get("summary", ""),
                json.dumps(record.get("key_points", []), ensure_ascii=False),
                json.dumps(record.get("tools_mentioned", []), ensure_ascii=False),
                json.dumps(record.get("deep_analysis", {}), ensure_ascii=False),
                record.get("usefulness_rating"),
                record.get("rating_reason"),
                created_at,
            ),
        )

    try:
        collection = _get_chroma_collection(chroma_path)
        collection.add(
            ids=[video_id],
            documents=[_build_search_text(record)],
            metadatas=[{"video_id": video_id, "category": record["category"]}],
        )
    except Exception as e:
        # Откатываем SQLite, чтобы не было записи без возможности её найти поиском.
        with sqlite3.connect(db_path) as conn:
            conn.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))
        raise StorageError(f"Не удалось сохранить в Chroma, откат SQLite выполнен: {e}")


if __name__ == "__main__":
    init_db()

    sample_record = {
        "video_id": "test123",
        "url": "https://www.youtube.com/watch?v=test123",
        "category": "crypto_trading",
        "summary": "Видео про скальпинг Bitcoin на 5-минутном графике через Binance.",
        "key_points": ["Использование RSI", "Фиксированный стоп-лосс 0.5%"],
        "tools_mentioned": ["Binance", "TradingView"],
        "deep_analysis": {
            "strategy_description": "Скальпинг с входом по RSI ниже 30",
            "strengths": ["Чёткие правила входа"],
            "weaknesses": ["Нет трейлинг-стопа, теряет крупные движения"],
            "risk_level": "средний",
        },
        "usefulness_rating": 7,
        "rating_reason": "Есть конкретные цифры входа и стоп-лосса",
    }

    try:
        save_knowledge_record(sample_record)
        print("Запись успешно сохранена в SQLite и Chroma")
    except StorageError as e:
        print(f"Ошибка: {e}")