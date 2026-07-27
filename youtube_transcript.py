"""
youtube_transcript.py

Модуль получения текста транскрипта YouTube-видео.
Работает независимо от LLM и базы данных — можно тестировать отдельно.
"""

from urllib.parse import urlparse, parse_qs

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)


class TranscriptError(Exception):
    """Базовая ошибка модуля транскрипта. Ловим её выше по стеку (например, в боте)."""


def extract_video_id(url: str) -> str:
    """
    Достаёт video_id из разных форматов ссылок YouTube:
    - https://www.youtube.com/watch?v=VIDEO_ID
    - https://youtu.be/VIDEO_ID
    - https://www.youtube.com/watch?v=VIDEO_ID&t=120s
    - https://www.youtube.com/shorts/VIDEO_ID
    """
    parsed = urlparse(url)

    if parsed.hostname == "youtu.be":
        video_id = parsed.path.lstrip("/")
        if video_id:
            return video_id

    if parsed.hostname and "youtube.com" in parsed.hostname:
        if parsed.path == "/watch":
            query = parse_qs(parsed.query)
            if "v" in query:
                return query["v"][0]
        if parsed.path.startswith("/shorts/"):
            return parsed.path.split("/shorts/")[1].split("/")[0]

    raise TranscriptError(f"Не удалось распознать video_id в ссылке: {url}")


def get_transcript(url: str, languages=("ru", "uk", "en")) -> str:
    """
    Возвращает текст транскрипта одной строкой.
    languages — приоритет языков субтитров: сначала ru, потом uk, потом en.
    """
    video_id = extract_video_id(url)
    ytt_api = YouTubeTranscriptApi()

    try:
        fetched_transcript = ytt_api.fetch(video_id, languages=list(languages))
    except TranscriptsDisabled:
        raise TranscriptError("У этого видео отключены субтитры.")
    except NoTranscriptFound:
        raise TranscriptError("Субтитры на указанных языках не найдены.")
    except VideoUnavailable:
        raise TranscriptError("Видео недоступно (приватное или удалено).")

    return " ".join(snippet.text for snippet in fetched_transcript)


if __name__ == "__main__":
    test_url = "https://www.youtube.com/watch?v=xHU5MHuUSKI&t=56s"
    try:
        text = get_transcript(test_url)
        print(f"Получено {len(text)} символов")
        print(text[:300])
    except TranscriptError as e:
        print(f"Ошибка: {e}")