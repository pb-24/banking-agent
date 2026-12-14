"""Central configuration. Values come from environment variables / .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
DB_PATH = os.getenv("DB_PATH", str(BASE_DIR / "data" / "support.db"))

# Temperatures: deterministic for classification/extraction, a little warmth for replies.
CLASSIFIER_TEMPERATURE = 0.0
RESPONSE_TEMPERATURE = 0.4
