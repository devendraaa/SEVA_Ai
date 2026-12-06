
import json
import logging
import time
from datetime import date
from pathlib import Path

from src.scraping.client import get_json, get_site_json
from src.scraping.config import (
    DELAY,
    DETAIL_URL,
    RAW_DIR,
    SITE_DETAIL_URL,
    SITE_FAQ_URL,
    SITE_DOCS_URL,
    SITE_SCHEME_URL,
)
from src.scraping.parser import (
    clean,
    label_of,
    parse_faqs,
    parse_documents,
)

logger = logging.getLogger(__name__)


def internal_id_from(detail):
    if not isinstance(detail, dict):
        return None

    data = detail.get("data", detail)
    return data.get("_id") if isinstance(data, dict) else None


def extract_links(value):
    links = []

    def walk(node):
        if isinstance(node, dict):
            url = node.get("link") or node.get("url")

            if url and isinstance(url, str):
                label = "".join(
                    child.get("text", "")
                    for child in node.get("children", [])
                    if isinstance(child, dict)
                )

                links.append({
                    "label": clean(label),
                    "url": url.strip(),
                })

            for child in node.values():
                walk(child)

        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(value)

    unique = {}
    for link in links:
        unique.setdefault(link["url"], link)

    return list(unique.values())


def get_apply_url(official_links, application_links):
    """
    Return only a clearly identified application URL.

    Never fall back to an arbitrary link.
    """

    strong_keywords = (
        "application portal",
        "apply online",
        "online application",
        "application form",
        "apply now",
        "online registration",
        "new registration",
    )

    keywords = (
        "registration",
        "application",
        "apply",
    )

    excluded_keywords = (
        "user manual",
        "guideline",
        "guidelines",
        "instruction",
        "instructions",
        "brochure",
        "notification",
        "advertisement",
        "document",
        "download",
        "circular",
        "pdf",
    )

    excluded_extensions = (
        ".pdf",
        ".doc",
        ".docx",
        ".xls",
        ".xlsx",
        ".ppt",
        ".pptx",
    )

    candidates = application_links + official_links
    seen = set()

    # Prefer explicit application-related labels.
    for priority in (strong_keywords, keywords):
        for link in candidates:
            if not isinstance(link, dict):
                continue

            url = link.get("url")
            label = (
                link.get("label")
                or link.get("title")
                or ""
            )

            if not isinstance(url, str) or not url.strip():
                continue

            url = url.strip()
            label = label.strip().lower()

            if url in seen:
                continue

            seen.add(url)

            if not url.startswith(("http://", "https://")):
                continue

            if any(word in label for word in excluded_keywords):
                continue

            url_path = url.split("?")[0].lower()

            if url_path.endswith(excluded_extensions):
                continue

            if any(word in label for word in priority):
                return url

    return None


def build_record(hit, detail, faqs, docs, internal_id):
    data = detail.get("data", detail)
    en = data.get("en", {})

    basic = en.get("basicDetails", {})
    content = en.get("schemeContent", {})
    eligibility = en.get("eligibilityCriteria", {})
    application = en.get("applicationProcess", [])
    references = content.get("references", []) or []

    official_links = [
        {
            "title": clean(ref.get("title")),
            "url": ref.get("url"),
        }
        for ref in references
        if isinstance(ref, dict) and ref.get("url")
    ]

    application_links = []

    for item in application:
        if not isinstance(item, dict):
            continue

        if item.get("url"):
            application_links.append({
                "label": clean(item.get("mode")),
                "url": item["url"],
            })

        application_links.extend(
            extract_links(item.get("process", []))
        )

    for link in official_links:
        title = (link.get("title") or "").lower()

        if any(word in title for word in (
            "application",
            "apply",
            "registration",
        )):
            application_links.append({
                "label": link["title"],
                "url": link["url"],
            })

    unique_links = {}

    for link in application_links:
        unique_links.setdefault(link["url"], link)

    application_links = list(unique_links.values())

    apply_url = get_apply_url(
        official_links,
        application_links,
    )

    apply_url_status = (
        "extracted" if apply_url else "not_found"
    )

    application_steps = []

    for item in application:
        if isinstance(item, dict):
            process = (
                item.get("process_md")
                or item.get("process")
                or ""
            )

            application_steps.append({
                "mode": item.get("mode"),
                "steps": clean(process),
            })

    slug = data.get("slug") or hit.get("slug")

    return {
        "scheme_id": hit.get("id"),
        "internal_id": internal_id,
        "slug": slug,
        "name": basic.get("schemeName") or hit.get("name"),
        "short_title": (
            basic.get("schemeShortTitle")
            or hit.get("short_title")
        ),

        "level": label_of(basic.get("level")),
        "ministry": None,
        "nodal_department": label_of(
            basic.get("nodalDepartmentName")
        ),
        "department": None,
        "states": (
            [label_of(basic["state"])]
            if basic.get("state")
            else hit.get("states")
        ),

        "categories": (
            basic.get("schemeCategory")
            or hit.get("categories")
            or []
        ),
        "tags": basic.get("tags") or hit.get("tags") or [],
        "target_beneficiaries": (
            basic.get("targetBeneficiaries") or []
        ),

        "status": None,
        "open_date": basic.get("schemeOpenDate"),
        "close_date": None,

        "brief_description": clean(
            content.get("briefDescription")
            or hit.get("brief")
        ),
        "details": clean(
            content.get("detailedDescription_md")
            or content.get("detailedDescription")
        ),
        "benefits": clean(
            content.get("benefits_md")
            or content.get("benefits")
        ),
        "exclusions": clean(
            content.get("exclusions_md")
            or content.get("exclusions")
        ),
        "eligibility": clean(
            eligibility.get("eligibilityDescription_md")
            or eligibility.get("eligibilityDescription")
        ),

        "application_process": application_steps,
        "documents_required": docs,
        "faqs": faqs,

        "apply_url": apply_url,
        "apply_url_status": apply_url_status,
        "apply_links": application_links,
        "official_links": official_links,

        "myscheme_url": (
            SITE_SCHEME_URL.format(slug=slug)
            if slug else None
        ),

        "source": "myscheme.gov.in",
        "fetched_on": date.today().isoformat(),
    }


def fetch_scheme(
    client,
    hit,
    raw_dir: Path = RAW_DIR,
    refetch_faqs=False,
):
    slug = hit.get("slug")

    if not slug:
        raise ValueError("Discovery result has no scheme slug.")

    raw_dir.mkdir(parents=True, exist_ok=True)
    cache = raw_dir / f"{slug}.json"

    # Rebuild the record from cache when available.
    if cache.exists() and not refetch_faqs:
        try:
            raw = json.loads(
                cache.read_text(encoding="utf-8")
            )

            if raw.get("complete") is True:
                return build_record(
                    hit,
                    raw["detail"],
                    parse_faqs(raw.get("faq_raw")),
                    parse_documents(raw.get("docs_raw")),
                    raw.get("internal_id"),
                )

        except (json.JSONDecodeError, KeyError, TypeError):
            logger.exception(
                "Invalid cache for scheme: %s. Refetching.",
                slug,
            )

    detail = get_json(
        client,
        DETAIL_URL,
        {"slug": slug, "lang": "en"},
    )
    time.sleep(DELAY)

    internal_id = internal_id_from(detail)

    # Fallback to website detail endpoint.
    if not detail or not internal_id:
        ok, site_detail = get_site_json(
            client,
            SITE_DETAIL_URL,
            {"slug": slug, "lang": "en"},
            slug,
        )
        time.sleep(DELAY)

        if ok and site_detail:
            detail = site_detail
            internal_id = internal_id_from(site_detail)

    if not detail:
        raise RuntimeError(
            f"Scheme detail fetch failed: {slug}"
        )

    if not internal_id:
        raise RuntimeError(
            f"Could not resolve internal ID: {slug}"
        )

    ok, faq_raw = get_site_json(
        client,
        SITE_FAQ_URL.format(id=internal_id),
        {"lang": "en"},
        slug,
    )
    time.sleep(DELAY)

    if not ok:
        raise RuntimeError(
            f"FAQ request failed after retries: {slug}"
        )

    ok, docs_raw = get_site_json(
        client,
        SITE_DOCS_URL.format(id=internal_id),
        {"lang": "en"},
        slug,
    )
    time.sleep(DELAY)

    if not ok:
        raise RuntimeError(
            f"Documents request failed after retries: {slug}"
        )

    raw = {
        "detail": detail,
        "internal_id": internal_id,
        "faq_raw": faq_raw,
        "docs_raw": docs_raw,
        "complete": True,
    }

    record = build_record(
        hit,
        detail,
        parse_faqs(faq_raw),
        parse_documents(docs_raw),
        internal_id,
    )

    if not record.get("scheme_id"):
        raise RuntimeError(
            f"Scheme ID missing from discovery result: {slug}"
        )

    # Cache only after all requests succeed.
    temp_cache = cache.with_suffix(".json.tmp")

    temp_cache.write_text(
        json.dumps(raw, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    temp_cache.replace(cache)

    return record
