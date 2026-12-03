
import html
import re


def clean(text) -> str:
    """Clean HTML entities, tags and whitespace."""
    if not text:
        return ""

    if isinstance(text, list):
        return "\n".join(
            clean(item) for item in text if item
        )

    text = str(text)

    for _ in range(3):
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
    """Find a key recursively in nested dictionaries/lists."""
    if isinstance(obj, dict):
        for name in names:
            if name in obj and obj[name]:
                return obj[name]

        for value in obj.values():
            result = find_key(value, *names)
            if result:
                return result

    elif isinstance(obj, list):
        for value in obj:
            result = find_key(value, *names)
            if result:
                return result

    return None


def label_of(value) -> str:
    if isinstance(value, dict):
        return clean(value.get("label") or value.get("name") or "")

    return clean(value)


def _looks_like_qa(items):
    return (
        isinstance(items, list)
        and bool(items)
        and all(isinstance(item, dict) for item in items)
        and any(
            "question" in item or "q" in item
            for item in items
        )
    )


def find_faq_list(obj):
    if _looks_like_qa(obj):
        return obj

    if isinstance(obj, dict):
        for key in obj:
            if "faq" in key.lower():
                result = find_faq_list(obj[key])
                if result:
                    return result

        for value in obj.values():
            result = find_faq_list(value)
            if result:
                return result

    elif isinstance(obj, list):
        for value in obj:
            result = find_faq_list(value)
            if result:
                return result

    return None


def parse_faqs(raw) -> list[dict]:
    if not raw:
        return []

    output = []

    for item in find_faq_list(raw) or []:
        question = (
            item.get("question")
            or item.get("q")
            or item.get("title")
        )

        answer = (
            item.get("answer_md")
            or item.get("answer")
            or item.get("a")
            or item.get("description")
            or ""
        )

        if question:
            output.append({
                "question": clean(question),
                "answer": clean(answer),
            })

    return output


def _extract_rich_text(node):
    """Extract actual text from nested rich-text structures."""
    if isinstance(node, str):
        return clean(node)

    if isinstance(node, list):
        return " ".join(
            text
            for text in (
                _extract_rich_text(item) for item in node
            )
            if text
        )

    if isinstance(node, dict):
        if node.get("text"):
            return clean(node["text"])

        return " ".join(
            text
            for text in (
                _extract_rich_text(value)
                for key, value in node.items()
                if key != "type"
            )
            if text
        )

    return ""


def _parse_document_markdown(markdown):
    """Extract document names from numbered or bulleted Markdown."""
    if not markdown:
        return []

    documents = []

    for line in markdown.splitlines():
        line = line.strip()

        if not line:
            continue

        if re.match(r"^\*\*?\s*Note\s*\d*\s*:", line, re.I):
            break

        match = re.match(
            r"^(?:\d+[.)]|[-*])\s+(.+)$",
            line,
        )

        if match:
            document = clean(match.group(1))

            if document:
                documents.append(document)

    return documents


def parse_documents(raw) -> list[str]:
    if not raw:
        return []

    markdown = find_key(
        raw,
        "documentsRequired_md",
        "documents_required_md",
        "documents_md",
    )

    documents = _parse_document_markdown(markdown)

    if documents:
        return documents

    structured = find_key(
        raw,
        "documents_required",
        "documentsRequired",
        "documents",
    )

    if not structured:
        return []

    output = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "list_item":
                text = _extract_rich_text(
                    node.get("children", [])
                )

                if text:
                    output.append(text)

                return

            for value in node.values():
                walk(value)

        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(structured)

    return list(dict.fromkeys(output))
