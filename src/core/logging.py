
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = PROJECT_ROOT / "artifacts" / "logs"

LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "seva_ai.log"


def setup_logging(
    level: int = logging.INFO,
) -> logging.Logger:

    # Configure the root logger so all application modules
    # can write to the same handlers.
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    if not root_logger.handlers:

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )

        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)

        file_handler = RotatingFileHandler(
            LOG_FILE,
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)

        root_logger.addHandler(console_handler)
        root_logger.addHandler(file_handler)

    # Keep the existing application logger.
    logger = logging.getLogger("seva_ai")
    logger.setLevel(level)
    logger.propagate = True

    return logger


logger = setup_logging()
