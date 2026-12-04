
import json
import os
import logging

from dotenv import load_dotenv

from src.scraping.client import make_client, get_json
from src.scraping.config import SEARCH_URL, PAGE_SIZE

load_dotenv()

logging.basicConfig(level=logging.WARNING)

TARGET_SLUGS = {"visvasi", "vpby"}


def find_scheme_records(client):
    offset = 0
    found = {}

    while True:
        params = {
            "lang": "en",
            "q": json.dumps([]),
            "keyword": "",
            "sort": "",
            "from": offset,
            "size": PAGE_SIZE,
        }

        response = get_json(client, SEARCH_URL, params)

        if not isinstance(response, dict):
            raise RuntimeError(
                f"Discovery request failed at offset {offset}"
            )

        payload = response.get("data", response)

        if not isinstance(payload, dict):
            raise RuntimeError("Invalid discovery response")

        hits = payload.get("hits", {})
        items = hits.get("items", []) if isinstance(hits, dict) else []

        if not items:
            break

        for item in items:
            fields = item.get("fields", item)
            slug = fields.get("slug")

            if slug in TARGET_SLUGS:
                found[slug] = item

                print("\n" + "=" * 70)
                print("FOUND:", slug)
                print("=" * 70)

                print(
                    json.dumps(
                        item,
                        indent=2,
                        ensure_ascii=False,
                        default=str,
                    )
                )

        offset += len(items)

        if len(items) < PAGE_SIZE:
            break

        if TARGET_SLUGS.issubset(found.keys()):
            break

    return found


def main():
    api_key = os.getenv("MYSCHEME_API_KEY")

    if not api_key:
        raise RuntimeError("MYSCHEME_API_KEY not found")

    with make_client(api_key) as client:
        found = find_scheme_records(client)

    print("\n" + "=" * 70)
    print("DISCOVERY INSPECTION SUMMARY")
    print("=" * 70)

    for slug in sorted(TARGET_SLUGS):
        if slug in found:
            print(f"{slug}: FOUND")
        else:
            print(f"{slug}: NOT FOUND")


if __name__ == "__main__":
    main()
