import os
from dotenv import load_dotenv

# грузим .env из корня проекта (ai-lab/)
load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# --- Режимы (ИНВАРИАНТ) ---
MODE_SHORT = "short"
MODE_DEFAULT = "default"
MODE_FULL = "full"

# Telegram limits
TELEGRAM_SAFE_LIMIT = 3500  # запас до 4096

