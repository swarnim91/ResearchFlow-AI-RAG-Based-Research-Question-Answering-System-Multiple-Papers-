import json
import os
import re
from pypdf import PdfReader
from config import METADATA_DIR


def extract_metadata(pdf_path):
    """Extract metadata from PDF."""
    filename = os.path.basename(pdf_path)
    try:
        reader = PdfReader(pdf_path)
        pdf_meta = reader.metadata or {}

        first_page = ""
        if reader.pages:
            first_page = reader.pages[0].extract_text() or ""

        lines = first_page.split("\n")[:10]
        title = ""
        authors = ""

        for line in lines:
            stripped = line.strip()
            if len(stripped) > 20 and not title:
                title = stripped
            if "author" in stripped.lower() or "@" in stripped:
                authors = stripped

        raw_title = pdf_meta.get("/Title")
        raw_author = pdf_meta.get("/Author")

        return {
            "title": title or (str(raw_title).strip() if raw_title else filename),
            "authors": authors or (str(raw_author).strip() if raw_author else "Unknown"),
            "year": extract_year(first_page),
            "filename": filename,
        }
    except Exception:
        return {
            "title": filename,
            "authors": "Unknown",
            "year": "Unknown",
            "filename": filename,
        }


def extract_year(text):
    """Extract publication year."""
    if not text:
        return "Unknown"
    years = re.findall(r"\b(?:19|20)\d{2}\b", text)
    if years:
        return years[0]
    return "Unknown"


def save_metadata(filename, metadata, metadata_dir=METADATA_DIR):
    """Save metadata to JSON file."""
    os.makedirs(metadata_dir, exist_ok=True)
    json_path = os.path.join(metadata_dir, f"{os.path.splitext(filename)[0]}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
