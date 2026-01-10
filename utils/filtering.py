
import re

# very simple heuristics for stock-market relevance
_STOCK_TERMS = [
    r"\bearnings\b", r"\bq[1-4]\b", r"\bguidance\b", r"\bipo\b", r"\bshares?\b",
    r"\bstock\b", r"\bstocks\b", r"\bdividend\b", r"\bbuyback\b", r"\bupgrade\b", r"\bdowngrade\b",
    r"\bnasdaq\b", r"\bnyse\b", r"\bnse\b", r"\bbse\b", r"\bsensex\b", r"\bnifty\b",
    r"\bmarket\b", r"\bindex\b", r"\bresults\b",
    # CSI 300 variants (China index) and related keywords
    r"\bcsi[ -]?300\b", r"\bchina stock[s]?\b", r"\bshanghai composite\b", r"\bshenzhen\b"
]

_COMPILED = re.compile("|".join(_STOCK_TERMS), flags=re.IGNORECASE)

def is_stock_market_related(text: str) -> bool:
    return bool(_COMPILED.search(text or ""))
