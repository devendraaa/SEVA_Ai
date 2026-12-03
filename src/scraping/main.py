
import argparse
import logging
import os

from dotenv import load_dotenv

from src.scraping.client import make_client
from src.scraping.config import EXPORT_DIR, RAW_DIR
from src.scraping.discovery import search_schemes
from src.scraping.extractor import fetch_scheme
from src.scraping.exporter import save_all

load_dotenv()

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Fetch scheme data from myscheme.gov.in"
    )

    parser.add_argument("--keyword", default="")
    parser.add_argument("--category")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--max", type=int)
    parser.add_argument("--refetch-faqs", action="store_true")
    parser.add_argument(
        "--api-key",
        default=os.getenv("MYSCHEME_API_KEY"),
    )

    args = parser.parse_args()

    if not args.api_key:
        parser.error("Set MYSCHEME_API_KEY in .env or pass --api-key.")

    if not (args.keyword or args.category or args.all):
        parser.error("Give --keyword, --category, or --all.")

    records = []
    seen = set()

    raw_dir = RAW_DIR
    export_dir = EXPORT_DIR

    raw_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    try:
        with make_client(args.api_key) as client:

            for hit in search_schemes(
                client,
                keyword=args.keyword,
                category=args.category,
                max_results=args.max,
            ):
                slug = hit.get("slug")

                if not slug or slug in seen:
                    continue

                seen.add(slug)

                record = fetch_scheme(
                    client,
                    hit,
                    raw_dir=raw_dir,
                    refetch_faqs=args.refetch_faqs,
                )

                if record:
                    records.append(record)

                    print(
                        f"[{len(records)}] {record['name'][:70]} "
                        f"FAQs={len(record.get('faqs') or [])} "
                        f"docs={len(record.get('documents_required') or [])}"
                    )

        # Merge and export once after scraping completes.
        save_all(
            records,
            out_dir=export_dir,
            name="schemes",
        )

        with_faq = sum(
            1 for record in records if record.get("faqs")
        )

        print(
            f"\nDone. Scraped {len(records)} schemes, "
            f"{with_faq} with FAQs."
        )
        print(f"Exports: {export_dir.resolve()}")
        print(f"Raw cache: {raw_dir.resolve()}")

    except Exception:
        logger.exception("Scraping process failed")
        raise


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    main()
