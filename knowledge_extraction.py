"""
knowledge_extraction.py

Модуль извлечения структурированных знаний из транскрипта видео.
Использует Groq (Llama 3.3) для категоризации, извлечения базовых фактов
и оценки полезности видео (usefulness_rating) — чтобы решить, стоит ли
тратить деньги на глубокий анализ через Claude.
Работает независимо от YouTube-модуля — можно тестировать на любом тексте.
"""

from dotenv import load_dotenv
load_dotenv()

import json
import os

from groq import Groq

CATEGORIES = ["crypto_trading", "ai_tools", "automation", "general_education"]
MODEL = "llama-3.3-70b-versatile"

# Диапазон допустимых оценок полезности видео.
MIN_RATING = 1
MAX_RATING = 10


class ExtractionError(Exception):
    """Ошибка модуля извлечения знаний. Ловим её выше по стеку (например, в боте)."""


EXTRACTION_PROMPT = """Ты — ассистент, который анализирует транскрипт видео и извлекает структурированные данные.

Верни ТОЛЬКО валидный JSON, без markdown-разметки, без пояснений до или после. Строго такой формат:

{{
  "category": "одна из: {categories}",
  "summary": "краткое описание видео, 2-3 предложения",
  "key_points": ["тезис 1", "тезис 2", "тезис 3"],
  "tools_mentioned": ["упомянутый инструмент 1", "упомянутый инструмент 2"],
  "usefulness_rating": "число от 1 до 10, см. критерии ниже",
  "rating_reason": "1 предложение — почему именно такая оценка"
}}

ВАЖНО: поля summary, key_points и rating_reason пиши НА УКРАИНСКОМ ЯЗЫКЕ
(українською мовою). Названия инструментов (tools_mentioned) оставляй как есть,
их не переводить.

Если инструменты не упоминались — верни пустой список для tools_mentioned.
Категорию выбирай строго из предложенного списка, ничего не придумывай.

Критерии usefulness_rating (насколько видео полезно и стоит ли его сохранять):
- 1-3: видео "вода" — общие мотивационные фразы, нет конкретных цифр, шагов или примеров.
- 4-6: есть немного полезного, но по большей части поверхностно.
- 7-8: достаточно конкретики (конкретные шаги, инструменты, цифры) — стоит сохранить.
- 9-10: очень конкретный, насыщенный практикой контент — обязательно сохранить.
Оценивай СТРОГО по наличию конкретики (цифры, названия инструментов, точные шаги,
настройки), а не по теме или "интересности" — видео без единой конкретной детали
не может получить оценку выше 3, даже если тема интересная.

Транскрипт видео:
{transcript}
"""


def _clean_json_response(raw_text: str) -> str:
    """Убирает markdown-обёртку (```json ... ```), если модель её всё же добавила."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    return text


def extract_knowledge(transcript: str, api_key: str | None = None) -> dict:
    """
    Отправляет транскрипт в Groq, получает категорию, summary, тезисы,
    инструменты и оценку полезности (usefulness_rating + rating_reason).
    api_key можно передать напрямую, иначе берётся из переменной окружения GROQ_API_KEY.
    """
    client = Groq(api_key=api_key or os.getenv("GROQ_API_KEY"))

    prompt = EXTRACTION_PROMPT.format(
        categories=", ".join(CATEGORIES),
        transcript=transcript,
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
    except Exception as e:
        raise ExtractionError(f"Ошибка обращения к Groq: {e}")

    raw_text = response.choices[0].message.content
    cleaned = _clean_json_response(raw_text)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        raise ExtractionError(f"Модель вернула невалидный JSON:\n{raw_text}")

    if data.get("category") not in CATEGORIES:
        raise ExtractionError(
            f"Модель вернула неизвестную категорию: {data.get('category')!r}"
        )

    # usefulness_rating может прийти как число или как строка ("8") — приводим
    # к int и проверяем диапазон, чтобы дальше по коду можно было доверять,
    # что это всегда корректное целое число от MIN_RATING до MAX_RATING.
    try:
        rating = int(data.get("usefulness_rating"))
    except (TypeError, ValueError):
        raise ExtractionError(
            f"Модель вернула нечисловой usefulness_rating: {data.get('usefulness_rating')!r}"
        )

    if not (MIN_RATING <= rating <= MAX_RATING):
        raise ExtractionError(
            f"usefulness_rating вне диапазона {MIN_RATING}-{MAX_RATING}: {rating}"
        )

    data["usefulness_rating"] = rating
    return data


if __name__ == "__main__":
    sample_transcript = (
        "In this video I'm going to show you my Bitcoin scalping strategy. "
        "I use a 5-minute chart with RSI and moving averages on Binance. "
        "The idea is to enter when RSI drops below 30 and exit at a 1% profit "
        "target. I also use TradingView for chart analysis and set stop "
        "losses at 0.5%."
    )

    try:
        result = extract_knowledge(sample_transcript)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except ExtractionError as e:
        print(f"Ошибка: {e}")