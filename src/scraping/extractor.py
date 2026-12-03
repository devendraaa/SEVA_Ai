
import json
import re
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
    find_key,
    label_of,
    parse_faqs,
    parse_documents,
)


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
                    "url": url,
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



def build_record(hit, detail, faqs, docs, internal_id):
    data = detail.get("data", detail)
    en = data.get("en", {})

    basic = en.get("basicDetails", {})
    content = en.get("schemeContent", {})
    eligibility = en.get("eligibilityCriteria", {})

    application = en.get("applicationProcess", [])
    references = content.get("references", []) or []

    # Official reference links
    official_links = [
        {
            "title": clean(ref.get("title")),
            "url": ref.get("url"),
        }
        for ref in references
        if isinstance(ref, dict) and ref.get("url")
    ]

    # Application links from application process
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

    # Include official references specifically identified as application portals.
    for link in official_links:
        title = link["title"].lower()

        if any(word in title for word in (
            "application",
            "apply",
            "registration",
        )):
            application_links.append({
                "label": link["title"],
                "url": link["url"],
            })

    # Remove duplicate URLs
    unique_links = {}

    for link in application_links:
        unique_links.setdefault(link["url"], link)

    application_links = list(unique_links.values())

    # Select the best primary application URL.
    apply_url = None

    for link in official_links:
        title = link["title"].lower()

        if "application portal" in title:
            apply_url = link["url"]
            break

    if not apply_url:
        for link in official_links:
            title = link["title"].lower()

            if any(word in title for word in (
                "application",
                "apply",
                "registration",
            )):
                apply_url = link["url"]
                break

    if not apply_url and application_links:
        apply_url = application_links[0]["url"]

    # Application process
    application_steps = []

    for item in application:
        if isinstance(item, dict):
            process = item.get("process_md") or item.get("process") or ""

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
        "short_title": basic.get("schemeShortTitle") or hit.get("short_title"),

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
            basic.get("schemeCategory") or hit.get("categories") or []
        ),
        "tags": basic.get("tags") or hit.get("tags") or [],
        "target_beneficiaries": basic.get("targetBeneficiaries") or [],

        "status": None,
        "open_date": basic.get("schemeOpenDate"),
        "close_date": None,

        "brief_description": clean(
            content.get("briefDescription") or hit.get("brief")
        ),
        "details": clean(
            content.get("detailedDescription_md")
            or content.get("detailedDescription")
        ),
        "benefits": clean(
            content.get("benefits_md") or content.get("benefits")
        ),
        "exclusions": clean(
            content.get("exclusions_md") or content.get("exclusions")
        ),
        "eligibility": clean(
            eligibility.get("eligibilityDescription_md")
            or eligibility.get("eligibilityDescription")
        ),

        "application_process": application_steps,
        "documents_required": docs,
        "faqs": faqs,

        "apply_url": apply_url,
        "apply_links": application_links,
        "official_links": official_links,

        "myscheme_url": (
            SITE_SCHEME_URL.format(slug=slug) if slug else None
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
        return None

    raw_dir.mkdir(parents=True, exist_ok=True)
    cache = raw_dir / f"{slug}.json"

    raw = (
        json.loads(cache.read_text(encoding="utf-8"))
        if cache.exists()
        else {}
    )

    dirty = False

    if not raw.get("detail"):
        raw["detail"] = get_json(
            client,
            DETAIL_URL,
            {"slug": slug, "lang": "en"},
        )
        time.sleep(DELAY)
        dirty = True

    scheme_id = raw.get("internal_id") or internal_id_from(
        raw.get("detail")
    )

    if not scheme_id:
        ok, site_detail = get_site_json(
            client,
            SITE_DETAIL_URL,
            {"slug": slug, "lang": "en"},
            slug,
        )
        time.sleep(DELAY)

        scheme_id = internal_id_from(site_detail)

        if site_detail and not raw.get("detail"):
            raw["detail"] = site_detail

        dirty = True

    raw["internal_id"] = scheme_id

    if not raw.get("detail"):
        print(f"    [skip] no detail for {slug}")
        return None

    if scheme_id:
        if refetch_faqs or "faq_raw" not in raw:
            ok, data = get_site_json(
                client,
                SITE_FAQ_URL.format(id=scheme_id),
                {"lang": "en"},
                slug,
            )
            time.sleep(DELAY)

            if ok:
                raw["faq_raw"] = data
                dirty = True

        if refetch_faqs or "docs_raw" not in raw:
            ok, data = get_site_json(
                client,
                SITE_DOCS_URL.format(id=scheme_id),
                {"lang": "en"},
                slug,
            )
            time.sleep(DELAY)

            if ok:
                raw["docs_raw"] = data
                dirty = True

    if dirty:
        cache.write_text(
            json.dumps(raw, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    faqs = parse_faqs(raw.get("faq_raw"))
    docs = parse_documents(raw.get("docs_raw"))

    if not raw.get("detail"):
        raise RuntimeError(f"Failed to fetch scheme detail: {slug}")

    return build_record(
        hit,
        raw["detail"],
        faqs,
        docs,
        scheme_id,
    )
