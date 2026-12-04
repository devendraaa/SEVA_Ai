
import logging
import time

import httpx

from src.scraping.config import (
    SITE_BASE,
    SITE_SCHEME_URL,
    TIMEOUT,
    RETRIES,
    DELAY,
)

logger = logging.getLogger(__name__)


def make_client(api_key: str) -> httpx.Client:
    headers = {
        "x-api-key": api_key,
        "Accept": "application/json, text/plain, */*",
        "Origin": SITE_BASE,
        "Referer": SITE_BASE + "/",
        "User-Agent": "Mozilla/5.0 (research tool for scheme-info RAG app)",
    }

    return httpx.Client(
        headers=headers,
        timeout=TIMEOUT,
        follow_redirects=True,
    )


def _wait(attempt):
    delay = DELAY * attempt * 2
    logger.info("Retrying request in %.1f seconds", delay)
    time.sleep(delay)


def get_json(client, url, params=None):
    for attempt in range(1, RETRIES + 1):
        try:
            response = client.get(url, params=params)

            if response.status_code == 200:
                return response.json()

            if response.status_code in (401, 403):
                raise RuntimeError(
                    f"{response.status_code}: Invalid or missing MYSCHEME_API_KEY"
                )

            if response.status_code in (400, 404):
                logger.warning(
                    "HTTP %s for %s",
                    response.status_code,
                    url,
                )
                return None

            logger.warning(
                "HTTP %s for %s (attempt %s/%s)",
                response.status_code,
                url,
                attempt,
                RETRIES,
            )

        except (httpx.HTTPError, ValueError):
            logger.exception(
                "API request failed (attempt %s/%s): %s",
                attempt,
                RETRIES,
                url,
            )

        if attempt < RETRIES:
            _wait(attempt)

    logger.error("API request exhausted retries: %s", url)
    return None


def get_site_json(client, url, params=None, slug=None):
    headers = (
        {"Referer": SITE_SCHEME_URL.format(slug=slug)}
        if slug else None
    )

    for attempt in range(1, RETRIES + 1):
        try:
            response = client.get(
                url,
                params=params,
                headers=headers,
            )

            if response.status_code == 200:
                return True, response.json()

            # These endpoints may legitimately have no FAQ/documents.
            if response.status_code in (400, 404):
                logger.info(
                    "No optional site data available: HTTP %s | %s",
                    response.status_code,
                    url,
                )
                return True, None

            logger.warning(
                "Site API HTTP %s (attempt %s/%s): %s",
                response.status_code,
                attempt,
                RETRIES,
                url,
            )

        except (httpx.HTTPError, ValueError):
            logger.exception(
                "Site API request failed (attempt %s/%s): %s",
                attempt,
                RETRIES,
                url,
            )

        if attempt < RETRIES:
            _wait(attempt)

    logger.error("Site API request exhausted retries: %s", url)
    return False, None
