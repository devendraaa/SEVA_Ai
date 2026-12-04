
import json
import logging
import time

from src.scraping.client import get_json
from src.scraping.config import SEARCH_URL, PAGE_SIZE, DELAY

logger = logging.getLogger(__name__)


def search_schemes(client, keyword="", category=None, max_results=None):
    filters = []

    if category:
        filters.append({
            "identifier": "schemeCategory",
            "value": category,
        })

    offset = 0
    total = None
    yielded = 0

    while True:
        params = {
            "lang": "en",
            "q": json.dumps(filters),
            "keyword": keyword,
            "sort": "",
            "from": offset,
            "size": PAGE_SIZE,
        }

        data = get_json(client, SEARCH_URL, params)

        if not isinstance(data, dict):
            raise RuntimeError(
                f"Scheme discovery failed at offset={offset}. "
                "The scrape cannot be considered complete."
            )

        payload = data.get("data", data)

        if not isinstance(payload, dict):
            raise RuntimeError(
                f"Invalid discovery response at offset={offset}"
            )

        hits = payload.get("hits", {})
        items = hits.get("items", []) if isinstance(hits, dict) else []

        if total is None:
            raw_total = (payload.get("summary") or {}).get("total")

            try:
                total = int(raw_total) if raw_total is not None else None
            except (TypeError, ValueError):
                total = None

            logger.info(
                "Discovery started | keyword=%r | category=%r | total=%s",
                keyword,
                category,
                total,
            )

        if not items:
            if total is not None and offset < total:
                raise RuntimeError(
                    f"Discovery returned an empty page at offset={offset}, "
                    f"but total={total}. Possible incomplete scrape."
                )
            break

        for item in items:
            fields = item.get("fields", item)

            yield {
                "id": item.get("id") or fields.get("id"),
                "slug": fields.get("slug"),
                "name": fields.get("schemeName"),
                "short_title": fields.get("schemeShortTitle"),
                "level": fields.get("level"),
                "states": fields.get("beneficiaryState"),
                "categories": fields.get("schemeCategory"),
                "tags": fields.get("tags"),
                "brief": fields.get("briefDescription"),
            }

            yielded += 1

            if max_results and yielded >= max_results:
                logger.info("Discovery stopped at max_results=%s", max_results)
                return

        offset += len(items)

        logger.info(
            "Discovery progress | discovered=%s | expected=%s",
            yielded,
            total if total is not None else "unknown",
        )

        if total is not None and offset >= total:
            break

        time.sleep(DELAY)

    if total is not None and yielded < total and not max_results:
        raise RuntimeError(
            f"Discovery incomplete: expected {total}, discovered {yielded}"
        )

    logger.info("Discovery completed | discovered=%s", yielded)
