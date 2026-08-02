import json
from pathlib import Path
from typing import Any, Dict, List

from rag.config import MIN_TEXT_CHARACTERS, RAG_READY_RECORDS_PATH, FULL_RECORDS_PATH

def get_document_text_length(record: Dict[str, Any]) -> int:
    document = record.get("document") or {}
    sections = document.get("sections") or []

    total_length = 0

    for section in sections:
        for paragraph in section.get("paragraphs") or []:
            text = str(paragraph.get("text") or "").strip()
            total_length += len(text)

    return total_length

with FULL_RECORDS_PATH.open("r", encoding="utf-8") as file:
    records: List[Dict[str, Any]] = json.load(file)

ready_records = [
    record
    for record in records
    if record.get("download_status") == "parsed"
    and get_document_text_length(record) >= MIN_TEXT_CHARACTERS
]

with RAG_READY_RECORDS_PATH.open("w", encoding="utf-8") as file:
    json.dump(
        ready_records,
        file,
        ensure_ascii=False,
        indent=4,
    )
    file.write("\n")

print(f"Records scanned    : {len(records)}")
print(f"Records accepted   : {len(ready_records)}")
print(f"Records rejected   : {len(records)-len(ready_records)}")
print(f"Output file        : {RAG_READY_RECORDS_PATH}")