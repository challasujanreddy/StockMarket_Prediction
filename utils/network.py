"""Network helpers with timeouts and retries."""
from typing import Optional
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import socket
import ssl
import urllib.request
import urllib.error

DEFAULT_TIMEOUT = 20  # seconds
MAX_RETRIES = 3

def get_session():
    """Get a requests Session with retries."""
    session = requests.Session()
    retries = Retry(
        total=MAX_RETRIES,
        backoff_factor=0.5,
        status_forcelist=[500, 502, 503, 504],
    )
    session.mount('http://', HTTPAdapter(max_retries=retries))
    session.mount('https://', HTTPAdapter(max_retries=retries))
    return session


from typing import Optional

def fetch_with_timeout(url: str, timeout: int = DEFAULT_TIMEOUT) -> Optional[bytes]:
    """Fetch URL content with timeout."""
    try:
        with get_session() as s:
            r = s.get(url, timeout=timeout, headers={"User-Agent": "news-sentiment-bot/1.0"})
            r.raise_for_status()
            return r.content
    except Exception:
        return None


class TimeoutFeedParser:
    """Wrapper for feedparser with timeout support."""
    def __init__(self, timeout: int = DEFAULT_TIMEOUT):
        self.timeout = timeout

    def parse(self, url: str):
        import feedparser
        # Set socket timeout for feedparser's urllib
        socket.setdefaulttimeout(self.timeout)
        try:
            return feedparser.parse(url)
        except (socket.timeout, ssl.SSLError, urllib.error.URLError):
            return feedparser.FeedParserDict()  # empty feed on timeout
        finally:
            socket.setdefaulttimeout(None)  # reset