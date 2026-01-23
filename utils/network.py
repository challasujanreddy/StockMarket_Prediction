import requests
import feedparser
import time
import random
from typing import Optional

# --- Configuration ---
# Random User Agents to prevent blocking
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
]

def get_session():
    """Returns a requests session with standard headers"""
    session = requests.Session()
    session.headers.update({
        "User-Agent": random.choice(USER_AGENTS),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Connection": "keep-alive"
    })
    return session

def fetch_with_timeout(url: str, timeout: int = 10) -> Optional[str]:
    """
    Fetches a URL with a timeout and error handling.
    Returns the text content or None if failed.
    """
    try:
        session = get_session()
        response = session.get(url, timeout=timeout)
        response.raise_for_status()
        return response.text
    except Exception as e:
        return None

class TimeoutFeedParser:
    """
    Wrapper around feedparser to allow for timeouts (since feedparser 
    sometimes hangs indefinitely on bad connections).
    """
    def parse(self, url: str, timeout: int = 10):
        # fetch content first using requests with timeout
        content = fetch_with_timeout(url, timeout)
        if content:
            # parse the string content
            return feedparser.parse(content)
        else:
            # return empty dict-like object if fetch failed
            return feedparser.parse("")
