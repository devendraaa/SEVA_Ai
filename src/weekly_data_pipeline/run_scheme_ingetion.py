
from weekly_data_pipeline.new_scheme_ingestion import ingest_new_schemes
import logging
import json
import traceback

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    force=True
)

logger = logging.getLogger(__name__)


def process_weekly_scheme_updates(
    comparison_report_path: str,
    old_dataset_path: str
) -> dict:

    try:
        print("\n========== SEVA AI WEEKLY INGESTION ==========")

        result = ingest_new_schemes(
            comparison_report_path=comparison_report_path,
            old_dataset_path=old_dataset_path
        )

        print("\n========== INGESTION RESULT ==========")
        print(json.dumps(result, indent=4, default=str))
        print("======================================")

        if result.get("success"):
            logger.info("Weekly ingestion completed successfully.")
        else:
            logger.error(
                "Weekly ingestion status: %s | Error: %s",
                result.get("status"),
                result.get("error")
            )

        return result

    except Exception as exc:
        logger.exception("Weekly ingestion runner failed.")

        return {
            "success": False,
            "status": "failed",
            "error": str(exc),
            "traceback": traceback.format_exc()
        }


if __name__ == "__main__":

    result = process_weekly_scheme_updates(
        comparison_report_path=(
            r"G:\SEVA_Ai\SEVA_Ai\artifacts\weekly_scheme_data"
            r"\verified_new_schemes.json"
        ),
        old_dataset_path=(
            r"G:\SEVA_Ai\SEVA_Ai\notebooks\data\analysis"
            r"\all_schemes.json"
        )
    )

    print("\nFinal status:", result.get("status"))
