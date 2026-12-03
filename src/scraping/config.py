
from pathlib import Path

# API endpoints
API_BASE = "https://api.myscheme.gov.in"
SITE_BASE = "https://www.myscheme.gov.in"

SEARCH_URL = f"{API_BASE}/search/v6/schemes"
DETAIL_URL = f"{API_BASE}/schemes/v6/public/schemes"

SITE_DETAIL_URL = f"{SITE_BASE}/api/apisetu/schemes"
SITE_FAQ_URL = f"{SITE_BASE}/api/apisetu/schemes/{{id}}/faqs"
SITE_DOCS_URL = f"{SITE_BASE}/api/apisetu/schemes/{{id}}/documents"
SITE_SCHEME_URL = f"{SITE_BASE}/schemes/{{slug}}"

# Scraping settings
PAGE_SIZE = 10
DELAY = 1.0
TIMEOUT = 30
RETRIES = 3

# Artifact directories
SCRAPING_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = SCRAPING_DIR / "artifacts"

RAW_DIR = ARTIFACTS_DIR / "raw"
EXPORT_DIR = ARTIFACTS_DIR / "exports"
SNAPSHOT_DIR = ARTIFACTS_DIR / "snapshots"
CHANGE_REPORT_DIR = ARTIFACTS_DIR / "change_reports"

CANDIDATE_DIR = ARTIFACTS_DIR / "candidates"
LOG_DIR = ARTIFACTS_DIR / "logs"

BATCH_SIZE = 50

for directory in (
    RAW_DIR,
    EXPORT_DIR,
    SNAPSHOT_DIR,
    CHANGE_REPORT_DIR,
    CANDIDATE_DIR,
    LOG_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)