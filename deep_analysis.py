"""
deep_analysis.py

Модуль глубокого анализа транскрипта через Claude.
Промпт зависит от категории видео (её определяет Groq на предыдущем шаге).
Работает независимо от других модулей — можно тестировать на любом тексте + категории.
"""

import json
import os

import anthropic

MODEL = "claude-sonnet-4-6"


class DeepAnalysisError(Exception):
    """Ошибка модуля глубокого анализа."""


# Общий "конверт" инструкции — одинаков для всех категорий.
# Используем %%TRANSCRIPT%% вместо {transcript}, потому что сама JSON-схема
# ниже содержит фигурные скобки — если оставить {transcript}, второй вызов
# .format() (уже с реальным транскриптом) попытается разобрать скобки схемы
# как плейсхолдеры и упадёт с KeyError. Уникальный токен решает это раз и навсегда.
_JSON_INSTRUCTION = (
    "Верни ТОЛЬКО валидный JSON, без markdown-разметки, без пояснений "
    "до или после. Строго такой формат:\n{schema}\n\n"
    "ВАЖНО: все текстовые ЗНАЧЕНИЯ полей (не названия самих полей JSON!) "
    "пиши на украинском языке (українською мовою).\n\n"
    "Транскрипт видео:\n%%TRANSCRIPT%%"
)

_PROMPTS = {
    "crypto_trading": _JSON_INSTRUCTION.format(
        schema="""{
  "strategy_description": "подробное, пошаговое описание торговой логики — как именно принимается решение о входе и выходе (4-6 предложений)",
  "entry_criteria": ["конкретное условие входа — с точными цифрами/индикаторами/паттернами, если они названы в видео"],
  "exit_criteria": ["конкретное условие выхода, тейк-профита или стоп-лосса — с точными цифрами, если названы"],
  "indicators_and_settings": ["конкретный индикатор/инструмент с его настройками (периоды, уровни, таймфреймы), если указаны"],
  "specific_numbers_and_examples": ["любые конкретные цифры, уровни цены, проценты, примеры сделок, упомянутые в видео дословно"],
  "market_context": "конкретные рынки/активы/торговые сессии/таймфреймы, если упомянуты — иначе укажи, что не уточняется",
  "strengths": ["сильная сторона 1", "сильная сторона 2"],
  "weaknesses": ["слабое место 1", "слабое место 2"],
  "risk_level": "низкий | средний | высокий"
}

ВАЖНО: извлекай КОНКРЕТНЫЕ детали, дословно упомянутые в видео — точные цифры, уровни, настройки индикаторов, реальные примеры. Не заменяй конкретику общими фразами вроде "использует индикаторы для входа" — называй, какие именно индикаторы и с какими настройками. Если автор НЕ называет конкретных чисел или уточнений по какому-то пункту — так и напиши ("конкретные уровни не указаны"), не выдумывай детали, которых не было в тексте."""
    ),
    "ai_tools": _JSON_INSTRUCTION.format(
        schema="""{
  "steps_described": ["конкретный шаг 1 — с названиями инструментов, настройками, командами, если указаны", "шаг 2"],
  "tools_required": ["конкретный инструмент 1 (с версией/тарифом, если упомянуты)", "инструмент 2"],
  "specific_details": ["конкретные цифры, настройки, промпты, команды или примеры, упомянутые в видео дословно"],
  "reproducibility": "легко повторить | требует опыта | сложно воспроизвести",
  "notes": "важные нюансы, ограничения или подводные камни, если есть"
}

ВАЖНО: извлекай КОНКРЕТНЫЕ детали (названия инструментов, настройки, конкретные шаги), а не общие формулировки вроде "настраивает инструмент". Если автор не приводит конкретики по какому-то пункту — честно укажи это, не выдумывай."""
    ),
    "automation": _JSON_INSTRUCTION.format(
        schema="""{
  "steps_described": ["конкретный шаг 1 — с названиями инструментов, настройками, командами, если указаны", "шаг 2"],
  "tools_required": ["конкретный инструмент 1 (с версией/тарифом, если упомянуты)", "инструмент 2"],
  "specific_details": ["конкретные цифры, настройки, промпты, команды или примеры, упомянутые в видео дословно"],
  "reproducibility": "легко повторить | требует опыта | сложно воспроизвести",
  "notes": "важные нюансы, ограничения или подводные камни, если есть"
}

ВАЖНО: извлекай КОНКРЕТНЫЕ детали (названия инструментов, настройки, конкретные шаги), а не общие формулировки вроде "настраивает инструмент". Если автор не приводит конкретики по какому-то пункту — честно укажи это, не выдумывай."""
    ),
    "general_education": _JSON_INSTRUCTION.format(
        schema="""{
  "key_insights": ["инсайт 1 — с конкретными фактами/цифрами/примерами, если они были в видео", "инсайт 2", "инсайт 3"],
  "specific_facts_and_examples": ["конкретные факты, цифры или примеры, упомянутые в видео дословно"],
  "practical_takeaways": ["что можно применить на практике — максимально конкретно"]
}

ВАЖНО: извлекай КОНКРЕТНЫЕ детали, а не общие формулировки. Если автор не приводит конкретики — честно укажи это, не выдумывай."""
    ),
}


def _clean_json_response(raw_text: str) -> str:
    """Убирает markdown-обёртку (```json ... ```), если модель её всё же добавила."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    return text


def deep_analyze(transcript: str, category: str, api_key: str | None = None) -> dict:
    """
    Отправляет транскрипт в Claude с промптом, специфичным под категорию.
    category должна быть одной из тех, что определяет knowledge_extraction.py.
    """
    if category not in _PROMPTS:
        raise DeepAnalysisError(
            f"Нет шаблона анализа для категории {category!r}. "
            f"Доступные категории: {list(_PROMPTS.keys())}"
        )

    client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
    prompt = _PROMPTS[category].replace("%%TRANSCRIPT%%", transcript)

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=3000,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as e:
        raise DeepAnalysisError(f"Ошибка обращения к Claude: {e}")

    raw_text = response.content[0].text
    cleaned = _clean_json_response(raw_text)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        raise DeepAnalysisError(f"Модель вернула невалидный JSON:\n{raw_text}")


if __name__ == "__main__":
    sample_transcript = (
        "In this video I'm going to show you my Bitcoin scalping strategy. "
        "I use a 5-minute chart with RSI and moving averages on Binance. "
        "The idea is to enter when RSI drops below 30 and exit at a 1% profit "
        "target. I also use TradingView for chart analysis and set stop "
        "losses at 0.5%. I don't use any take profit trailing, just fixed "
        "targets, which sometimes means I miss bigger moves."
    )

    try:
        result = deep_analyze(sample_transcript, category="crypto_trading")
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except DeepAnalysisError as e:
        print(f"Ошибка: {e}")