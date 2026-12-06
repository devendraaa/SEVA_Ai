
import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from src.scraping.client import make_client
from src.scraping.config import BATCH_SIZE, CANDIDATE_DIR, LOG_DIR, RAW_DIR
from src.scraping.discovery import search_schemes
from src.scraping.extractor import fetch_scheme

load_dotenv()

logger = logging.getLogger(__name__)

CHECKPOINT_FILE = CANDIDATE_DIR / "monitor_checkpoint.json"

# These schemes were discovered, but their detail APIs returned data=null.
# Keep them out of retries and do not treat them as missing schemes.
SKIPPED_SLUGS = {"visvasi", "vpby"}


def setup_logging(run_id):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"monitor_{run_id}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    logger.info("Log file: %s", log_file)


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_path.replace(path)


def load_checkpoint():
    if not CHECKPOINT_FILE.exists():
        return None

    try:
        state = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        logger.exception("Could not read monitoring checkpoint.")
        raise

    if not isinstance(state, dict):
        raise ValueError("Invalid monitoring checkpoint format.")

    return state


def save_checkpoint(state):
    save_json(CHECKPOINT_FILE, state)


def new_run():
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    return {
        "run_id": run_id,
        "status": "running",
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "completed_at": None,
        "records": [],
        "completed_slugs": [],
        "failed": {},
        "skipped": {},
        "candidate_file": None,
    }


def publish_candidates(state):
    records = state["records"]
    if not records:
        raise RuntimeError("No scheme records collected.")

    run_id = state["run_id"]
    candidate_path = CANDIDATE_DIR / f"schemes_{run_id}.json"
    latest_path = CANDIDATE_DIR / "latest.json"

    save_json(candidate_path, records)
    save_json(latest_path, records)

    state["candidate_file"] = str(candidate_path.resolve())
    state["status"] = "completed"
    state["completed_at"] = datetime.now().isoformat(timespec="seconds")
    save_checkpoint(state)

    logger.info("Candidate snapshot published: %s", candidate_path)
    logger.info("Latest candidate updated: %s", latest_path)


def run_monitoring(api_key, batch_size, fresh=False):
    if fresh:
        if CHECKPOINT_FILE.exists():
            CHECKPOINT_FILE.unlink()
        state = new_run()
    else:
        state = load_checkpoint()
        if state is None:
            state = new_run()
        elif state.get("status") == "completed":
            raise RuntimeError(
                "The previous monitoring run is already completed. "
                "Use --fresh to start the next run."
            )

    run_id = state["run_id"]
    setup_logging(run_id)

    records = state.get("records", [])
    completed = set(state.get("completed_slugs", []))
    failed = state.get("failed", {})
    skipped = state.get("skipped", {})

    # Migrate the two known unavailable schemes from older checkpoints.
    for slug in SKIPPED_SLUGS:
        previous_failure = failed.pop(slug, None)
        skipped.setdefault(
            slug,
            previous_failure or {
                "slug": slug,
                "status": "detail_data_unavailable",
                "reason": "Skipped by configuration; detail API returned no data.",
                "skipped_at": datetime.now().isoformat(timespec="seconds"),
            },
        )

    # Prevent duplicate records if a checkpoint was edited manually.
    record_slugs = {
        record.get("slug")
        for record in records
        if record.get("slug")
    }
    completed.update(record_slugs)

    state["records"] = records
    state["completed_slugs"] = sorted(completed)
    state["failed"] = failed
    state["skipped"] = skipped
    state["status"] = "running"
    save_checkpoint(state)

    raw_dir = RAW_DIR / "monitoring" / run_id
    raw_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    processed_since_checkpoint = 0
    batch_number = 0

    logger.info("=" * 65)
    logger.info("Monitoring run: %s", run_id)
    logger.info("Completed schemes already saved: %s", len(completed))
    logger.info("Previously failed schemes to retry: %s", len(failed))
    logger.info("Skipped schemes: %s", len(skipped))
    logger.info("Batch size: %s", batch_size)
    logger.info("=" * 65)

    try:
        with make_client(api_key) as client:
            for hit in search_schemes(client):
                slug = hit.get("slug")

                if not slug:
                    logger.warning(
                        "Discovery returned a scheme without a slug: %s",
                        hit.get("name"),
                    )
                    raise RuntimeError(
                        "Discovery returned a scheme without a slug."
                    )

                if slug in completed or slug in skipped:
                    continue

                # Add known unavailable schemes to skipped if newly discovered.
                if slug in SKIPPED_SLUGS:
                    skipped[slug] = {
                        "slug": slug,
                        "scheme_name": hit.get("name"),
                        "status": "detail_data_unavailable",
                        "reason": "Skipped by configuration.",
                        "skipped_at": datetime.now().isoformat(
                            timespec="seconds"
                        ),
                    }
                    failed.pop(slug, None)
                    processed_since_checkpoint += 1
                    continue

                try:
                    record = fetch_scheme(
                        client,
                        hit,
                        raw_dir=raw_dir,
                        refetch_faqs=False,
                    )

                    if not record:
                        raise RuntimeError("Extractor returned no record.")

                    records.append(record)
                    completed.add(slug)
                    failed.pop(slug, None)

                    logger.info(
                        "SUCCESS | %s | %s | completed=%s",
                        slug,
                        record.get("name"),
                        len(completed),
                    )

                except Exception as exc:
                    failed[slug] = {
                        "slug": slug,
                        "scheme_name": hit.get("name"),
                        "error": str(exc),
                        "failed_at": datetime.now().isoformat(
                            timespec="seconds"
                        ),
                    }
                    logger.exception("FAILED | %s | %s", slug, hit.get("name"))

                processed_since_checkpoint += 1

                if processed_since_checkpoint >= batch_size:
                    batch_number += 1
                    state["records"] = records
                    state["completed_slugs"] = sorted(completed)
                    state["failed"] = failed
                    state["skipped"] = skipped
                    state["last_batch"] = batch_number
                    state["updated_at"] = datetime.now().isoformat(
                        timespec="seconds"
                    )
                    save_checkpoint(state)

                    elapsed = (time.monotonic() - started) / 60
                    logger.info(
                        "BATCH %s SAVED | completed=%s | failed=%s | "
                        "skipped=%s | records=%s | elapsed=%.2f minutes",
                        batch_number,
                        len(completed),
                        len(failed),
                        len(skipped),
                        len(records),
                        elapsed,
                    )
                    processed_since_checkpoint = 0

        # Save remaining progress after the final partial batch.
        state["records"] = records
        state["completed_slugs"] = sorted(completed)
        state["failed"] = failed
        state["skipped"] = skipped
        state["updated_at"] = datetime.now().isoformat(timespec="seconds")

        if processed_since_checkpoint:
            save_checkpoint(state)

        elapsed = (time.monotonic() - started) / 60

        logger.info("=" * 65)
        logger.info("Scraping discovery finished.")
        logger.info("Successfully completed: %s", len(completed))
        logger.info("Failed schemes: %s", len(failed))
        logger.info("Skipped schemes: %s", len(skipped))
        logger.info("Elapsed time: %.2f minutes", elapsed)

        if failed:
            state["status"] = "incomplete"
            state["elapsed_minutes"] = round(elapsed, 2)
            save_checkpoint(state)
            logger.error(
                "Monitoring incomplete. Candidate was NOT published. "
                "Run the same command again to retry failed schemes."
            )
            return 1

        state["elapsed_minutes"] = round(elapsed, 2)
        publish_candidates(state)

        logger.info("Monitoring completed successfully.")
        logger.info("Production exports were not modified.")
        logger.info("Ingestion and indexing were not started.")
        return 0

    except KeyboardInterrupt:
        state["records"] = records
        state["completed_slugs"] = sorted(completed)
        state["failed"] = failed
        state["skipped"] = skipped
        state["status"] = "interrupted"
        state["updated_at"] = datetime.now().isoformat(timespec="seconds")
        save_checkpoint(state)

        logger.warning(
            "Monitoring interrupted. Checkpoint saved. Run again to resume."
        )
        return 130

    except Exception:
        state["records"] = records
        state["completed_slugs"] = sorted(completed)
        state["failed"] = failed
        state["skipped"] = skipped
        state["status"] = "incomplete"
        state["updated_at"] = datetime.now().isoformat(timespec="seconds")
        save_checkpoint(state)

        logger.exception("Monitoring stopped unexpectedly. Checkpoint preserved.")
        raise


def main():
    parser = argparse.ArgumentParser(
        description="Monitor myScheme scheme updates."
    )
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--api-key", default=os.getenv("MYSCHEME_API_KEY"))

    args = parser.parse_args()

    if not args.monitor:
        parser.error("Use --monitor to start the monitoring workflow.")
    if not args.api_key:
        parser.error("Set MYSCHEME_API_KEY in your .env file.")
    if args.batch_size < 1:
        parser.error("--batch-size must be greater than zero.")

    try:
        return run_monitoring(
            api_key=args.api_key,
            batch_size=args.batch_size,
            fresh=args.fresh,
        )
    except Exception:
        logging.basicConfig(level=logging.ERROR)
        logger.exception("Could not start monitoring.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
