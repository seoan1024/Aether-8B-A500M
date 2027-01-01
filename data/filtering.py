"""Text normalization and exact deduplication for corpus preparation."""
import hashlib
import re
import unicodedata


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def clean(text):
    # Preserve paragraph and code structure.
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[^\S\n]+\n", "\n", text.replace("\r\n", "\n").replace("\r", "\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def stable_id(text):
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def filter_record(record, text_key="text", min_chars=80):
    text = record.get(text_key)
    if not isinstance(text, str):
        return None
    text = clean(text)
    # These strings map to dedicated control-token IDs in our tokenizer.
    # Reject them in raw web text so corpus content cannot inject protocol.
    if len(text) < min_chars or "\x00" in text or "<|" in text:
        return None
    return {**record, text_key: text, "doc_id": stable_id(text)}


def deduplicate(records):
    seen = set()
    for row in records:
        key = row.get("doc_id") or stable_id(row.get("text", ""))
        if key not in seen:
            seen.add(key)
            yield row
