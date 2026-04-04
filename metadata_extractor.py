import re
import json
import os
from pypdf import PdfReader
from config import METADATA_DIR

def extract_metadata(pdf_path):
    """Extract metadata from PDF."""
    try:
        reader = PdfReader(pdf_path)
        metadata = reader.metadata
        
        # Extract from first page (usually contains title, authors)
        first_page = reader.pages[0].extract_text()
        
        # Try to extract title (usually first few lines)
        lines = first_page.split('\n')[:10]
        title = ""
        authors = ""
        
        # Simple extraction (enhance based on paper format)
        for i, line in enumerate(lines):
            if len(line) > 20 and not title:
                title = line.strip()
            if 'author' in line.lower() or '@' in line:
                authors = line.strip()
        
        return {
            'title': title or metadata.get('/Title', 'Unknown'),
            'authors': authors or metadata.get('/Author', 'Unknown'),
            'year': extract_year(first_page),
            'filename': os.path.basename(pdf_path)
        }
    except Exception as e:
        return {
            'title': os.path.basename(pdf_path),
            'authors': 'Unknown',
            'year': 'Unknown',
            'filename': os.path.basename(pdf_path)
        }

def extract_year(text):
    """Extract publication year."""
    years = re.findall(r'\b(19|20)\d{2}\b', text)
    if years:
        return years[0]
    return 'Unknown'

def save_metadata(filename, metadata):
    """Save metadata to JSON file."""
    os.makedirs(METADATA_DIR, exist_ok=True)
    json_path = os.path.join(METADATA_DIR, f"{os.path.splitext(filename)[0]}.json")
    with open(json_path, 'w') as f:
        json.dump(metadata, f, indent=2)