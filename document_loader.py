"""
Document loader module for DocuMind AI.
Extracts text and metadata from PDF, DOCX, TXT, Markdown, and Web URLs.
"""

import io
import re
from typing import List, Dict, Any


def load_file(file_name: str, file_bytes: bytes) -> List[Dict[str, Any]]:
    """
    Parse uploaded file bytes into a list of document chunks/pages with metadata.
    Returns:
        List of dicts: [{"text": str, "metadata": {"source": str, "page": int}}]
    """
    ext = file_name.split(".")[-1].lower() if "." in file_name else ""
    documents = []

    if ext == "pdf":
        documents = _load_pdf(file_name, file_bytes)
    elif ext in ["docx", "doc"]:
        documents = _load_docx(file_name, file_bytes)
    elif ext in ["txt", "md", "csv", "json", "py", "html"]:
        documents = _load_text(file_name, file_bytes)
    else:
        documents = _load_text(file_name, file_bytes)

    return documents


def load_url(url: str) -> List[Dict[str, Any]]:
    """
    Fetch a web page or article and extract clean readable text.
    """
    try:
        import requests
        from bs4 import BeautifulSoup

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        resp = requests.get(url.strip(), headers=headers, timeout=12)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.content, "html.parser")

        # Remove scripts, styles, navigations, footers
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg", "aside"]):
            tag.decompose()

        # Extract title
        title = soup.title.string.strip() if soup.title and soup.title.string else url

        # Find main article content if available
        article = soup.find("article") or soup.find("main") or soup.find("div", class_=re.compile(r"content|body|post", re.I))
        target_container = article if article else soup.body or soup

        paragraphs = [p.get_text(separator=" ", strip=True) for p in target_container.find_all(["p", "h1", "h2", "h3", "h4", "li"])]
        full_text = "\n\n".join([p for p in paragraphs if len(p) > 20])

        if not full_text.strip():
            # Fallback to general get_text
            full_text = target_container.get_text(separator="\n", strip=True)

        if not full_text.strip():
            return [{"text": "[Empty or unreadable web page]", "metadata": {"source": url, "title": title}}]

        return [{
            "text": full_text,
            "metadata": {
                "source": url,
                "title": title,
                "page": 1,
                "type": "webpage"
            }
        }]
    except Exception as e:
        return [{
            "text": f"[Error fetching URL {url}: {e}]",
            "metadata": {"source": url, "error": str(e), "page": 1}
        }]


def _load_pdf(file_name: str, file_bytes: bytes) -> List[Dict[str, Any]]:
    docs = []
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        for page_idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                docs.append({
                    "text": text,
                    "metadata": {
                        "source": file_name,
                        "page": page_idx + 1,
                        "total_pages": len(reader.pages)
                    }
                })
    except Exception as e:
        docs.append({
            "text": f"[Error reading PDF: {e}]",
            "metadata": {"source": file_name, "page": 1, "error": str(e)}
        })
    return docs


def _load_docx(file_name: str, file_bytes: bytes) -> List[Dict[str, Any]]:
    docs = []
    try:
        import docx
        doc = docx.Document(io.BytesIO(file_bytes))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        
        current_chunk = []
        current_len = 0
        section_idx = 1
        
        for p in paragraphs:
            current_chunk.append(p)
            current_len += len(p)
            if current_len >= 1500:
                docs.append({
                    "text": "\n\n".join(current_chunk),
                    "metadata": {
                        "source": file_name,
                        "page": section_idx,
                        "section": f"Section {section_idx}"
                    }
                })
                current_chunk = []
                current_len = 0
                section_idx += 1
                
        if current_chunk:
            docs.append({
                "text": "\n\n".join(current_chunk),
                "metadata": {
                    "source": file_name,
                    "page": section_idx,
                    "section": f"Section {section_idx}"
                }
            })
    except Exception as e:
        docs.append({
            "text": f"[Error reading DOCX: {e}]",
            "metadata": {"source": file_name, "page": 1, "error": str(e)}
        })
    return docs


def _load_text(file_name: str, file_bytes: bytes) -> List[Dict[str, Any]]:
    try:
        try:
            text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1", errors="replace")
        
        text = text.strip()
        if not text:
            return []
            
        return [{
            "text": text,
            "metadata": {
                "source": file_name,
                "page": 1,
                "length": len(text)
            }
        }]
    except Exception as e:
        return [{
            "text": f"[Error reading text file: {e}]",
            "metadata": {"source": file_name, "page": 1, "error": str(e)}
        }]
