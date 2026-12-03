
import json
import time

from src.scraping.client import get_json
from src.scraping.config import SEARCH_URL, PAGE_SIZE, DELAY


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

        if not data:
            raise RuntimeError(
                f"Scheme discovery failed at offset={offset}. "
                "Stopping to avoid treating an incomplete scrape as complete."
            )

        payload = data.get("data", data)
        hits = payload.get("hits", {})
        items = hits.get("items", []) if isinstance(hits, dict) else []

        if total is None:
            total = (payload.get("summary") or {}).get("total")
            print(
                f"[search] keyword={keyword!r} "
                f"category={category!r} -> total={total}"
            )

        if not items:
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
                return

        offset += PAGE_SIZE

        if total is not None and offset >= total:
            break

        time.sleep(DELAY)
