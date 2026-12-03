#!/usr/bin/env python3
"""
myscheme_fetcher_v3.py
----------------------
Search myscheme.gov.in by keyword / category and save full scheme data:
details, benefits, eligibility, application process, DOCUMENTS, FAQs, links.

Endpoints (found by inspecting the website's own network calls):
  search   : https://api.myscheme.gov.in/search/v6/schemes            (needs x-api-key)
  detail   : https://api.myscheme.gov.in/schemes/v6/public/schemes?slug=...  (cached from earlier runs)
  fallback : https://www.myscheme.gov.in/api/apisetu/schemes?slug=...&lang=en
  FAQs     : https://www.myscheme.gov.in/api/apisetu/schemes/{_id}/faqs?lang=en
  docs     : https://www.myscheme.gov.in/api/apisetu/schemes/{_id}/documents?lang=en
  ({_id} is the scheme's INTERNAL id from the detail response, not the search id)

Setup:
    uv add httpx python-dotenv
    .env:  MYSCHEME_API_KEY=<x-api-key from DevTools>

Usage:
    uv run --active python scheme_fetch3.py --keyword health --out healthcare
    uv run --active python scheme_fetch3.py --keyword health --out healthcare --refetch-faqs
    uv run --active python scheme_fetch3.py --category "Health & Wellness" --out health_cat
    uv run --active python scheme_fetch3.py --all --out all_schemes

Output in ./output/<out>/ :
    <out>.json / <out>.jsonl     full records (FAQs + documents included)
    <out>.csv                    flat summary (+ faq_count, doc_count)
    <out>_faqs_long.csv          one row per FAQ
    raw/<slug>.json              cached raw responses (resume support)
"""

import argparse
import csv
import html
import json
import os
import re
import sys
import time
from datetime import date
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
API_BASE = "https://api.myscheme.gov.in"
SITE_BASE = "https://www.myscheme.gov.in"
SEARCH_URL = f"{API_BASE}/search/v6/schemes"
DETAIL_URL = f"{API_BASE}/schemes/v6/public/schemes"                 # ?slug=&lang=en
SITE_DETAIL_URL = f"{SITE_BASE}/api/apisetu/schemes"                 # ?slug=&lang=en
SITE_FAQ_URL = f"{SITE_BASE}/api/apisetu/schemes/{{id}}/faqs"        # ?lang=en
SITE_DOCS_URL = f"{SITE_BASE}/api/apisetu/schemes/{{id}}/documents"  # ?lang=en
SITE_SCHEME_URL = SITE_BASE + "/schemes/{slug}"

PAGE_SIZE = 10
DELAY = 1.0
TIMEOUT = 30
RETRIES = 3


# ----------------------------------------------------------------------------
# HTTP helpers
# ----------------------------------------------------------------------------
def make_client(api_key: str) -> httpx.Client:
    headers = {
        "x-api-key": api_key,
        "Accept": "application/json, text/plain, */*",
        "Origin": SITE_BASE,
        "Referer": SITE_BASE + "/",
        "User-Agent": "Mozilla/5.0 (research tool for scheme-info RAG app)",
    }
    return httpx.Client(headers=headers, timeout=TIMEOUT, follow_redirects=True)


def get_json(client, url, params=None):
    """Search/detail calls on api.myscheme.gov.in. Exits on bad key."""
    for attempt in range(1, RETRIES + 1):
        try:
            r = client.get(url, params=params)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (401, 403):
                sys.exit(f"[!] {r.status_code}: x-api-key missing/invalid. "
                         "Copy it from DevTools -> Network -> request headers.")
            if r.status_code in (400, 404):
                return None
            print(f"    HTTP {r.status_code} for {url} (attempt {attempt})")
        except (httpx.HTTPError, ValueError) as e:
            print(f"    error: {e} (attempt {attempt})")
        time.sleep(DELAY * attempt * 2)
    return None


def get_site_json(client, url, params=None, slug=None):
    """
    Calls on www.myscheme.gov.in/api/apisetu/... Returns (ok, data).
      ok=True,  data=<json>   success
      ok=True,  data=None     genuinely no data (400/404)
      ok=False, data=None     transient failure -> don't cache, retry next run
    """
    headers = {"Referer": SITE_SCHEME_URL.format(slug=slug)} if slug else None
    for attempt in range(1, RETRIES + 1):
        try:
            r = client.get(url, params=params, headers=headers)
            if r.status_code == 200:
                return True, r.json()
            if r.status_code in (400, 404):
                return True, None
            print(f"    HTTP {r.status_code} for {url} (attempt {attempt})")
        except (httpx.HTTPError, ValueError) as e:
            print(f"    error: {e} (attempt {attempt})")
        time.sleep(DELAY * attempt * 2)
    return False, None


# ----------------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------------
def search_schemes(client, keyword="", category=None, max_results=None):
    filters = []
    if category:
        filters.append({"identifier": "schemeCategory", "value": category})

    offset, total, yielded = 0, None, 0
    while True:
        params = {"lang": "en", "q": json.dumps(filters), "keyword": keyword,
                  "sort": "", "from": offset, "size": PAGE_SIZE}
        data = get_json(client, SEARCH_URL, params)
        if not data:
            break

        payload = data.get("data", data)
        hits = payload.get("hits", {})
        items = hits.get("items", []) if isinstance(hits, dict) else []
        if total is None:
            total = (payload.get("summary") or {}).get("total")
            print(f"[search] keyword={keyword!r} category={category!r} -> total={total}")
        if not items:
            break

        for it in items:
            f = it.get("fields", it)
            yield {
                "id": it.get("id") or f.get("id"),
                "slug": f.get("slug"),
                "name": f.get("schemeName"),
                "short_title": f.get("schemeShortTitle"),
                "level": f.get("level"),
                "states": f.get("beneficiaryState"),
                "categories": f.get("schemeCategory"),
                "tags": f.get("tags"),
                "brief": f.get("briefDescription"),
            }
            yielded += 1
            if max_results and yielded >= max_results:
                return

        offset += PAGE_SIZE
        if total is not None and offset >= total:
            break
        time.sleep(DELAY)


# ----------------------------------------------------------------------------
# Cleaning / parsing
# ----------------------------------------------------------------------------
def clean(text) -> str:
    if not text:
        return ""
    if isinstance(text, list):
        return "\n".join(clean(t) for t in text if t)
    text = str(text)
    for _ in range(3):                      # &amp;quot; -> &quot; -> "
        new = html.unescape(text)
        if new == text:
            break
        text = new
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def find_key(obj, *names):
    if isinstance(obj, dict):
        for n in names:
            if n in obj and obj[n]:
                return obj[n]
        for v in obj.values():
            r = find_key(v, *names)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, *names)
            if r:
                return r
    return None


def label_of(v) -> str:
    if isinstance(v, dict):
        return clean(v.get("label") or v.get("name") or "")
    return clean(v)


def _looks_like_qa(lst) -> bool:
    return (isinstance(lst, list) and lst and all(isinstance(x, dict) for x in lst)
            and any(("question" in x or "q" in x) for x in lst))


def find_faq_list(obj):
    if _looks_like_qa(obj):
        return obj
    if isinstance(obj, dict):
        for k in obj:
            if "faq" in k.lower():
                r = find_faq_list(obj[k])
                if r:
                    return r
        for v in obj.values():
            r = find_faq_list(v)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_faq_list(v)
            if r:
                return r
    return None


def parse_faqs(raw) -> list[dict]:
    """Response shape: {data: {en: {faqs: [{question, answer...}]}}}"""
    if not raw:
        return []
    out = []
    for it in find_faq_list(raw) or []:
        q = it.get("question") or it.get("q") or it.get("title")
        a = (it.get("answer_md") or it.get("answer") or it.get("a")
             or it.get("description") or "")
        if q:
            out.append({"question": clean(q), "answer": clean(a)})
    return out


def _doc_item_to_text(d) -> str:
    if isinstance(d, str):
        return clean(d)
    if isinstance(d, dict):
        for k in ("documents_required_md", "document_md", "title", "name",
                  "documentName", "description"):
            if d.get(k):
                return clean(d[k])
        strings = [clean(v) for v in d.values() if isinstance(v, str) and v.strip()]
        return "\n".join(s for s in strings if s)
    return clean(d)


def parse_documents(raw) -> list[str]:
    """Response shape: {data: {en: {documents_required: [...]}}}"""
    if not raw:
        return []
    md = find_key(raw, "documents_required", "documents_required_md",
                  "documentsRequired", "documents_md", "documents")
    if isinstance(md, list):
        return [t for t in (_doc_item_to_text(d) for d in md) if t]
    if md:
        t = _doc_item_to_text(md)
        return [t] if t else []
    return []


# ----------------------------------------------------------------------------
# Record builder
# ----------------------------------------------------------------------------
def build_record(hit, detail, faqs, docs, internal_id) -> dict:
    d = detail or {}
    d = d.get("data", d)
    en = d.get("en", d) if isinstance(d, dict) else {}

    basic = en.get("basicDetails", {}) if isinstance(en, dict) else {}
    content = en.get("schemeContent", {}) if isinstance(en, dict) else {}
    elig = en.get("eligibilityCriteria", {}) if isinstance(en, dict) else {}
    process = en.get("applicationProcess", []) if isinstance(en, dict) else []

    refs = content.get("references", []) or find_key(en, "references") or []
    links = [{"title": clean(r.get("title")), "url": r.get("url")}
             for r in refs if isinstance(r, dict) and r.get("url")]

    app_steps = []
    for p in process if isinstance(process, list) else []:
        if isinstance(p, dict):
            app_steps.append({"mode": p.get("mode"),
                              "steps": clean(p.get("process_md") or p.get("process"))})

    slug = hit.get("slug")
    return {
        "scheme_id": hit.get("id"),
        "internal_id": internal_id,
        "slug": slug,
        "name": hit.get("name") or clean(basic.get("schemeName")),
        "short_title": hit.get("short_title"),
        "level": hit.get("level") or label_of(basic.get("level")),
        "ministry": label_of(find_key(basic, "nodalMinistryName", "ministry")),
        "department": label_of(find_key(basic, "implementingAgency", "department")),
        "states": hit.get("states"),
        "categories": hit.get("categories"),
        "tags": hit.get("tags"),
        "target_beneficiaries": find_key(basic, "targetBeneficiaries"),
        "brief_description": clean(hit.get("brief") or content.get("briefDescription")),
        "details": clean(content.get("detailedDescription_md") or content.get("detailedDescription")),
        "benefits": clean(content.get("benefits_md") or content.get("benefits")),
        "exclusions": clean(content.get("exclusions_md") or content.get("exclusions")),
        "eligibility": clean(elig.get("eligibilityDescription_md") or elig.get("eligibilityDescription")),
        "application_process": app_steps,
        "documents_required": docs,
        "faqs": faqs,
        "official_links": links,
        "myscheme_url": SITE_SCHEME_URL.format(slug=slug) if slug else None,
        "source": "myscheme.gov.in",
        "fetched_on": date.today().isoformat(),
    }


# ----------------------------------------------------------------------------
# Fetch one scheme
# ----------------------------------------------------------------------------
def internal_id_from(detail) -> str | None:
    if not detail:
        return None
    d = detail.get("data", detail) if isinstance(detail, dict) else {}
    if isinstance(d, dict) and d.get("_id"):
        return d["_id"]
    return None


def fetch_scheme(client, hit, raw_dir: Path, refetch_faqs: bool) -> dict | None:
    slug = hit.get("slug")
    if not slug:
        return None

    cache = raw_dir / f"{slug}.json"
    raw = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    dirty = False

    # 1) scheme detail
    if not raw.get("detail"):
        raw["detail"] = get_json(client, DETAIL_URL, {"slug": slug, "lang": "en"})
        time.sleep(DELAY)
        dirty = True

    # 2) internal _id (needed for faqs/documents)
    sid = raw.get("internal_id") or internal_id_from(raw.get("detail"))
    if not sid:
        ok, site_detail = get_site_json(client, SITE_DETAIL_URL,
                                        {"slug": slug, "lang": "en"}, slug)
        time.sleep(DELAY)
        sid = internal_id_from(site_detail)
        if site_detail and not raw.get("detail"):
            raw["detail"] = site_detail
        dirty = True
    raw["internal_id"] = sid

    if not raw.get("detail"):
        print(f"    [skip] no detail for {slug}")
        return None

    # 3) FAQs + documents
    if sid:
        if refetch_faqs or "faq_raw" not in raw:
            ok, data = get_site_json(client, SITE_FAQ_URL.format(id=sid),
                                     {"lang": "en"}, slug)
            time.sleep(DELAY)
            if ok:
                raw["faq_raw"] = data
                dirty = True
        if refetch_faqs or "docs_raw" not in raw:
            ok, data = get_site_json(client, SITE_DOCS_URL.format(id=sid),
                                     {"lang": "en"}, slug)
            time.sleep(DELAY)
            if ok:
                raw["docs_raw"] = data
                dirty = True
    else:
        print(f"    [warn] no internal _id for {slug}; FAQs skipped")

    if dirty:
        cache.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    faqs = parse_faqs(raw.get("faq_raw"))
    docs = parse_documents(raw.get("docs_raw"))
    return build_record(hit, raw["detail"], faqs, docs, sid)


# ----------------------------------------------------------------------------
# Save
# ----------------------------------------------------------------------------
def save_all(records, out_dir: Path, name: str):
    (out_dir / f"{name}.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cols = ["scheme_id", "internal_id", "name", "level", "ministry", "states",
            "categories", "brief_description", "faq_count", "doc_count", "myscheme_url"]
    with open(out_dir / f"{name}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            row = {k: r.get(k) for k in cols}
            row["faq_count"] = len(r.get("faqs") or [])
            row["doc_count"] = len(r.get("documents_required") or [])
            for k in ("states", "categories"):
                if isinstance(row[k], list):
                    row[k] = "; ".join(map(str, row[k]))
            w.writerow(row)

    with open(out_dir / f"{name}_faqs_long.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scheme_id", "name", "url", "question", "answer"])
        for r in records:
            for qa in r.get("faqs") or []:
                w.writerow([r["scheme_id"], r["name"], r["myscheme_url"],
                            qa["question"], qa["answer"]])


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Fetch scheme data from myscheme.gov.in")
    ap.add_argument("--keyword", default="")
    ap.add_argument("--category")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--max", type=int)
    ap.add_argument("--out", default="schemes")
    ap.add_argument("--refetch-faqs", action="store_true",
                    help="redo FAQs/documents even if already cached")
    ap.add_argument("--api-key", default=os.getenv("MYSCHEME_API_KEY"))
    args = ap.parse_args()

    if not args.api_key:
        sys.exit("Set MYSCHEME_API_KEY in .env or pass --api-key.")
    if not (args.keyword or args.category or args.all):
        sys.exit("Give --keyword, --category, or --all.")

    out_dir = Path("output") / args.out
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    records, seen = [], set()
    with make_client(args.api_key) as client:
        for hit in search_schemes(client, args.keyword, args.category, args.max):
            if hit["slug"] in seen:
                continue
            seen.add(hit["slug"])
            rec = fetch_scheme(client, hit, raw_dir, args.refetch_faqs)
            if rec:
                records.append(rec)
                print(f"[{len(seen)}] {rec['name'][:70]}  "
                      f"FAQs={len(rec['faqs'])} docs={len(rec['documents_required'])}")
            if records and len(records) % 25 == 0:
                save_all(records, out_dir, args.out)

    save_all(records, out_dir, args.out)
    with_faq = sum(1 for r in records if r["faqs"])
    print(f"\nDone. {len(records)} schemes, {with_faq} with FAQs. "
          f"Saved to {out_dir.resolve()}")


if __name__ == "__main__":
    main()