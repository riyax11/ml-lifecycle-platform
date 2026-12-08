import os
from datetime import datetime, timezone
from pathlib import Path

import requests

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def send_telegram(message):
    """Send a Telegram message. Returns True if it was delivered."""
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return False
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": message},
            timeout=10,
        )
        return response.ok
    except requests.RequestException:
        return False


def send_alert(message, log_path="logs/alerts.log"):
    """Always save the alert to a local log, and also try Telegram."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat()
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"[{stamp}]\n{message}\n---\n")
    return send_telegram(message)