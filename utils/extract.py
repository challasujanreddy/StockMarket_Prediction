
from __future__ import annotations
import trafilatura, re

def clean_text(s: str|None) -> str:
    if not s:
        return ""
    # Strip extra whitespace and boilerplate artifacts
    s = re.sub(r"\s+", " ", s).strip()
    return s

def extract_main_text(url: str, downloaded: bytes|None=None) -> str:
    """Best-effort article extraction with trafilatura.
    If `downloaded` is provided (html bytes), use it; else let trafilatura fetch.
    Returns empty string if extraction fails.
    """
    try:
        if downloaded is None:
            downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return ""
        text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
        return clean_text(text)
    except Exception:
        return ""
