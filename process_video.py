"""
process_video.py

Оркестратор: связывает 4 готовых модуля в один поток обработки одного видео.
Разбит на два независимых шага, чтобы между ними можно было "поставить паузу"
(например, показать пользователю summary и подождать нажатия кнопки в Telegram):

  1. quick_probe(url)        -> транскрипт + быстрая категоризация (Groq).
  2. deepen_and_save(probe)  -> глубокий анализ (Claude) + сохранение в базу.

process_video(url) — тонкая обёртка для ручного запуска из терминала,
вызывает обе функции подряд, как раньше.

Запуск: python process_video.py
"""
from dotenv import load_dotenv
load_dotenv()

from youtube_transcript import get_transcript, extract_video_id, TranscriptError
from knowledge_extraction import extract_knowledge, ExtractionError
from deep_analysis import deep_analyze, DeepAnalysisError
from storage import init_db, save_knowledge_record, StorageError

# Groq имеет лимит токенов на один запрос (TPM). Для категоризации и короткого
# summary не нужен весь транскрипт целиком — достаточно начала видео.
GROQ_INPUT_LIMIT = 12000  # символов, не токенов — запас с большим отступом

# Claude тарифицируется по объёму текста (вход + выход). Чтобы стоимость
# анализа ОДНОГО видео не могла случайно превысить ~5 центов даже на очень
# длинных видео, ограничиваем входной transcript. 20000, а не 30000: кириллица
# даёт заметно больше токенов на тот же объём символов, чем английский.
CLAUDE_INPUT_LIMIT = 20000  # символов — расчитано под бюджет ~5 центов/видео


def quick_probe(url: str) -> dict:
    """
    Шаги 1-2: транскрипт + быстрая категоризация (Groq). Бесплатно/почти бесплатно.
    Ничего не сохраняет в базу и не трогает Claude.

    Возвращает dict с ключами: video_id, url, transcript (полный, необрезанный),
    extraction (результат Groq: category, summary, key_points, tools_mentioned).

    Поднимает TranscriptError или ExtractionError — ловить выше по стеку
    (в CLI или в Telegram-боте).
    """
    print("Шаг 1/2: получаю транскрипт...")
    transcript = get_transcript(url)
    video_id = extract_video_id(url)
    print(f"  Получено {len(transcript)} символов. video_id = {video_id}")

    transcript_for_groq = transcript[:GROQ_INPUT_LIMIT]

    print("Шаг 2/2: категоризация и извлечение фактов (Groq)...")
    extraction = extract_knowledge(transcript_for_groq)
    print(f"  Категория: {extraction['category']}")
    print(f"  Summary: {extraction['summary']}")

    return {
        "video_id": video_id,
        "url": url,
        "transcript": transcript,
        "extraction": extraction,
    }


def deepen_and_save(probe_result: dict) -> dict:
    """
    Шаги 3-4: глубокий анализ (Claude, платно) + сохранение в SQLite и Chroma.
    Принимает на вход ровно то, что вернула quick_probe().

    Возвращает сохранённый record (тот же словарь, что ушёл в save_knowledge_record).

    Поднимает DeepAnalysisError или StorageError — ловить выше по стеку.
    """
    transcript = probe_result["transcript"]
    extraction = probe_result["extraction"]

    transcript_for_claude = transcript[:CLAUDE_INPUT_LIMIT]

    print("Шаг 3/4: глубокий анализ (Claude)...")
    deep_result = deep_analyze(transcript_for_claude, category=extraction["category"])
    print(f"  Глубокий анализ получен ({len(deep_result)} полей).")

    record = {
        "video_id": probe_result["video_id"],
        "url": probe_result["url"],
        "category": extraction["category"],
        "summary": extraction["summary"],
        "key_points": extraction.get("key_points", []),
        "tools_mentioned": extraction.get("tools_mentioned", []),
        "deep_analysis": deep_result,
        "usefulness_rating": extraction.get("usefulness_rating"),
        "rating_reason": extraction.get("rating_reason"),
    }

    print("Шаг 4/4: сохранение в базу знаний...")
    save_knowledge_record(record)
    print("Готово: видео обработано и сохранено в базу знаний.")

    return record


def process_video(url: str) -> None:
    """Ручной прогон одного видео через весь пайплайн (для запуска из терминала)."""
    init_db()

    try:
        probe_result = quick_probe(url)
    except TranscriptError as e:
        print(f"Остановка на транскрипте: {e}")
        return
    except ExtractionError as e:
        print(f"Остановка на Groq: {e}")
        return

    try:
        deepen_and_save(probe_result)
    except DeepAnalysisError as e:
        print(f"Остановка на Claude: {e}")
        return
    except StorageError as e:
        print(f"Не сохранено: {e}")
        return


if __name__ == "__main__":
    video_url = input("Вставь ссылку на YouTube-видео: ").strip()
    process_video(video_url)