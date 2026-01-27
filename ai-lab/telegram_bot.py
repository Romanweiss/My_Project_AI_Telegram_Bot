from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    filters,
)

from bot.config import BOT_TOKEN
from bot.handlers import (
    start_cmd,
    help_cmd,
    about_cmd,
    reset_cmd,
    short_cmd,
    default_cmd,
    full_cmd,
    on_callback,
    on_user_text,
    on_user_non_text,
)


def main():
    if not BOT_TOKEN:
        raise RuntimeError("BOT_TOKEN is not set. Put it into .env")

    app = Application.builder().token(BOT_TOKEN).build()

    # Commands
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("about", about_cmd))
    app.add_handler(CommandHandler("reset", reset_cmd))
    app.add_handler(CommandHandler("short", short_cmd))
    app.add_handler(CommandHandler("default", default_cmd))
    app.add_handler(CommandHandler("full", full_cmd))

    # Inline callbacks
    app.add_handler(CallbackQueryHandler(on_callback))

    # Messages (ВАЖНО: без дублей)
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_user_text))
    app.add_handler(MessageHandler(~filters.TEXT & ~filters.COMMAND, on_user_non_text))

    app.run_polling()


if __name__ == "__main__":
    main()
