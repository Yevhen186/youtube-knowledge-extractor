"""
telegram_bot.py

v2.4: полный цикл — проба (бесплатно) -> summary + рейтинг + кнопки ->
решение пользователя -> (если "Углубить") платный анализ + сохранение
+ результат анализа отправляется в чат.

Кнопки привязаны к конкретному видео через callback_data ("deepen:video_id"
и "skip:video_id") и остаются рабочими сколько угодно долго — данные лежат
в почекальне на диске (storage.pending_probes), а не в оперативной памяти.

Важно: сообщение с summary и рейтингом (то, что показывается вместе с
кнопками) НИКОГДА не редактируется и не исчезает — все ответы бота на
нажатие кнопки идут ОТДЕЛЬНЫМИ новыми сообщениями.

Безопасность: бот реагирует ТОЛЬКО на один Telegram user_id, заданный
в .env как ALLOWED_USER_ID. Сообщения от любого другого пользователя
молча игнорируются (без ответа) — см. _is_allowed_user().

Логирование: все действия и ошибки пишутся в bot.log (и одновременно
в терминал, если он открыт) — нужно, чтобы при автозапуске в фоне
(без видимого окна) можно было потом открыть bot.log и увидеть, что
случилось.

Повторные ссылки: если видео уже есть в базе, бот показывает сохранённые
summary и рейтинг вместо простого "уже есть" — чтобы напомнить, о чём
было видео, без повторной траты денег на анализ.
"""

from dotenv import load_dotenv
load_dotenv()

import asyncio
import os
import re

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from deep_analysis import DeepAnalysisError
from knowledge_extraction import ExtractionError
from process_video import deepen_and_save, quick_probe
from storage import (
    StorageError,
    delete_pending_probe,
    get_pending_probe,
    get_record,
    init_db,
    save_pending_probe,
    video_exists,
)
from youtube_transcript import TranscriptError, extract_video_id

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("bot.log", encoding="utf-8"),  # пишет в файл
        logging.StreamHandler(),  # и одновременно в терминал, если он открыт
    ],
)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

# Telegram не разрешает сообщения длиннее этого количества символов.
TELEGRAM_MESSAGE_LIMIT = 4096

# Единственный Telegram user_id, которому бот разрешает пользоваться собой.
# os.getenv() всегда возвращает строку — приводим к int один раз при старте,
# чтобы дальше сравнивать число с числом (update.effective_user.id — тоже int).
ALLOWED_USER_ID = int(os.getenv("ALLOWED_USER_ID"))


def _is_allowed_user(update: Update) -> bool:
    """Проверяет, что сообщение пришло от владельца бота, а не от кого-то ещё."""
    return update.effective_user.id == ALLOWED_USER_ID


def extract_url_from_text(text: str) -> str | None:
    """
    Ищет в произвольном тексте подстроку, похожую на ссылку (начинается с http).
    Если находит — возвращает очищенную ссылку (без хвостовых знаков препинания).
    Если не находит — возвращает None.
    """
    match = re.search(r"https?://\S+", text)
    if not match:
        return None

    url = match.group(0)
    url = url.rstrip('.,!?)"\'»›')
    return url


def _format_probe_message(probe_result: dict) -> str:
    """Собирает текст сообщения с summary и рейтингом для показа перед кнопками."""
    extraction = probe_result["extraction"]
    rating = extraction["usefulness_rating"]

    return (
        f"Категорія: {extraction['category']}\n"
        f"Рейтинг корисності: {rating}/10 — {extraction['rating_reason']}\n\n"
        f"{extraction['summary']}\n\n"
        f"Заглибити аналіз (платно, ~$0.05) чи пропустити це відео?"
    )


def _format_existing_record_message(record: dict) -> str:
    """
    Показывает summary и рейтинг уже сохранённого видео (без кнопок) —
    для случая, когда пользователь прислал ссылку на видео, которое уже
    есть в базе. Для видео, сохранённых до появления рейтинга, покажет
    "не вказано" вместо числа — это ожидаемо, не ошибка.
    """
    rating = record.get("usefulness_rating")
    reason = record.get("rating_reason")

    rating_line = f"{rating}/10 — {reason}" if rating is not None else "не вказано (старий запис)"

    return (
        f"Це відео вже є в базі.\n\n"
        f"Категорія: {record['category']}\n"
        f"Рейтинг корисності: {rating_line}\n\n"
        f"{record['summary']}"
    )


def _build_probe_keyboard(video_id: str) -> InlineKeyboardMarkup:
    """Строит две кнопки под сообщением, привязанные к конкретному video_id."""
    buttons = [
        [
            InlineKeyboardButton("Заглибити", callback_data=f"deepen:{video_id}"),
            InlineKeyboardButton("Пропустити", callback_data=f"skip:{video_id}"),
        ]
    ]
    return InlineKeyboardMarkup(buttons)


def _format_deep_analysis_text(record: dict) -> str:
    """
    Собирает читаемый текст из deep_analysis для отправки в чат.
    Работает с любой категорией — просто проходит по всем полям словаря,
    не завися от конкретной схемы (у каждой категории свои поля).
    """
    lines = ["Глибокий аналіз:"]
    deep = record.get("deep_analysis", {})

    for key, value in deep.items():
        if isinstance(value, list):
            lines.append(f"\n{key}:")
            for item in value:
                lines.append(f"  - {item}")
        else:
            lines.append(f"\n{key}: {value}")

    return "\n".join(lines)


def _split_into_chunks(text: str, limit: int = TELEGRAM_MESSAGE_LIMIT) -> list[str]:
    """
    Режет длинный текст на части не длиннее limit символов, стараясь резать
    по переносу строки (чтобы не разрывать предложение посередине), а не
    ровно по символу limit.
    """
    chunks = []
    remaining = text

    while len(remaining) > limit:
        split_at = remaining.rfind("\n", 0, limit)
        if split_at == -1:
            split_at = limit
        chunks.append(remaining[:split_at])
        remaining = remaining[split_at:]

    chunks.append(remaining)
    return chunks


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_allowed_user(update):
        # Чужой пользователь — молча ничего не делаем и не отвечаем.
        return

    try:
        text = update.message.text

        url = extract_url_from_text(text)
        if url is None:
            await update.message.reply_text("Не знайшов посилання. Надішли посилання на відео.")
            return

        try:
            video_id = extract_video_id(url)
        except TranscriptError as e:
            await update.message.reply_text(f"Не вдалося розпізнати відео: {e}")
            return

        if video_exists(video_id):
            record = get_record(video_id)
            await update.message.reply_text(_format_existing_record_message(record))
            return

        await update.message.reply_text("Аналізую відео (безкоштовна проба)...")

        try:
            # asyncio.to_thread — чтобы медленные сетевые вызовы (YouTube, Groq)
            # не блокировали бота для других сообщений, пока идёт проба.
            probe_result = await asyncio.to_thread(quick_probe, url)
        except TranscriptError as e:
            await update.message.reply_text(f"Не вдалося отримати транскрипт: {e}")
            return
        except ExtractionError as e:
            await update.message.reply_text(f"Помилка категоризації (Groq): {e}")
            return

        save_pending_probe(probe_result)

        await update.message.reply_text(
            _format_probe_message(probe_result),
            reply_markup=_build_probe_keyboard(video_id),
        )

    except Exception:
        # Ловим вообще всё непредвиденное, чего мы не ждали заранее
        # (баг, неожиданный формат данных и т.п.). exc_info=True записывает
        # в bot.log полный traceback — чтобы при разборе не гадать, что
        # случилось, а сразу видеть точную строку и причину ошибки.
        logger.error("Непередбачена помилка в handle_message", exc_info=True)
        await update.message.reply_text(
            "Сталася непередбачена помилка. Деталі записано в bot.log."
        )


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_allowed_user(update):
        # Чужой пользователь нажал кнопку (например, если случайно увидел
        # чужой пересланный экран) — молча игнорируем, даже "часики"
        # на кнопке не убираем, чтобы никак не подтверждать, что бот живой.
        return

    query = update.callback_query

    try:
        # answer() убирает "часики" на кнопке в интерфейсе Telegram — обязательно
        # вызывать, иначе кнопка будет выглядеть "подвисшей" у пользователя.
        await query.answer()

        action, video_id = query.data.split(":", 1)

        probe_result = get_pending_probe(video_id)
        if probe_result is None:
            # Отдельным новым сообщением — исходное сообщение с summary и
            # кнопками не трогаем вообще.
            await query.message.reply_text("Це відео вже оброблено раніше.")
            return

        if action == "skip":
            delete_pending_probe(video_id)
            await query.message.reply_text("Пропущено. Відео не збережено.")
            return

        if action == "deepen":
            await query.message.reply_text("Заглиблюю аналіз (Claude)...")
            try:
                # Опять asyncio.to_thread — deepen_and_save тоже делает медленный
                # сетевой запрос (к Claude) и пишет в базу.
                record = await asyncio.to_thread(deepen_and_save, probe_result)
            except DeepAnalysisError as e:
                await query.message.reply_text(f"Помилка глибокого аналізу (Claude): {e}")
                return
            except StorageError as e:
                await query.message.reply_text(f"Не вдалося зберегти: {e}")
                return

            delete_pending_probe(video_id)
            await query.message.reply_text("Готово: відео проаналізовано і збережено в базу знань.")

            # Отправляем сам результат анализа, разбивая на части, если он
            # длиннее лимита Telegram.
            analysis_text = _format_deep_analysis_text(record)
            for chunk in _split_into_chunks(analysis_text):
                await query.message.reply_text(chunk)
            return

    except Exception:
        logger.error("Непередбачена помилка в handle_callback", exc_info=True)
        await query.message.reply_text(
            "Сталася непередбачена помилка. Деталі записано в bot.log."
        )


def main() -> None:
    init_db()
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    app = Application.builder().token(token).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_handler(CallbackQueryHandler(handle_callback))
    logger.info("Бот запущен, жду сообщений...")
    app.run_polling()


if __name__ == "__main__":
    main()