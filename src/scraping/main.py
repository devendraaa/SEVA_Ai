
import argparse
import json
import logging
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from src.scraping.client import make_client
from src.scraping.config import CANDIDATE_DIR, EXPORT_DIR, RAW_DIR
from src.scraping.discovery import search_schemes
from src.scraping.extractor import fetch_scheme
from src.scraping.exporter import save_all

load_dotenv()
logger = logging.getLogger(__name__)


def save_candidates(records):
    if not records:
        raise RuntimeError("No schemes scraped. Candidate file was not created.")

    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate_path = CANDIDATE_DIR / f"schemes_{run_id}.json"
    latest_path = CANDIDATE_DIR / "latest.json"

    content = json.dumps(records, ensure_ascii=False, indent=2)

    candidate_path.write_text(content, encoding="utf-8")
    latest_path.write_text(content, encoding="utf-8")

    print(f"\nCandidate snapshot: {candidate_path}")
    print(f"Latest candidate: {latest_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Fetch scheme data from myscheme.gov.in"
    )

    parser.add_argument("--keyword", default="")
    parser.add_argument("--category")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--max", type=int)
    parser.add_argument("--refetch-faqs", action="store_true")
    parser.add_argument(
        "--api-key",
        default=os.getenv("MYSCHEME_API_KEY"),
    )

    args = parser.parse_args()

    if not args.api_key:
        parser.error("Set MYSCHEME_API_KEY in .env or pass --api-key.")

    if args.monitor and (args.keyword or args.category or args.max):
        parser.error("--monitor runs a complete scrape; don't combine it with filters.")

    if not args.monitor and not (args.keyword or args.category or args.all):
        parser.error("Give --keyword, --category, --all, or --monitor.")

    records = []
    seen = set()

    # A separate cache for every monitoring run forces fresh API requests.
    if args.monitor:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_dir = RAW_DIR / "monitoring" / run_id
    else:
        raw_dir = RAW_DIR

    raw_dir.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        with make_client(args.api_key) as client:
            for hit in search_schemes(
                client,
                keyword=args.keyword,
                category=args.category,
                max_results=None if args.monitor else args.max,
            ):
                slug = hit.get("slug")

                if not slug or slug in seen:
                    continue

                seen.add(slug)

                record = fetch_scheme(
                    client,
                    hit,
                    raw_dir=raw_dir,
                    refetch_faqs=args.monitor or args.refetch_faqs,
                )

                if record:
                    records.append(record)
                    print(
                        f"[{len(records)}] {record['name'][:70]} "
                        f"FAQs={len(record.get('faqs') or [])}"
                    )

        if args.monitor:
            save_candidates(records)
            print(f"\nMonitoring scrape completed: {len(records)} schemes.")
            print("Existing exports were not modified.")
        else:
            save_all(records, out_dir=EXPORT_DIR, name="schemes")
            print(f"\nScraping completed: {len(records)} schemes.")

    except Exception:
        logger.exception("Scraping process failed")
        raise


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    main()
