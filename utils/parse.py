"""Lightweight heuristics to extract financial entities from article text.

This is intentionally dependency-free and conservative. It extracts:
- candidate company names (capitalized word sequences)
- percent changes (e.g. "5%", "5 percent")
- numeric values with currency symbols (₹, $, £, EUR, USD)
- event keywords (earnings, ipo, dividend, guidance, upgrade, downgrade)
"""
from __future__ import annotations
import re
from typing import List, Dict

_PERCENT_RE = re.compile(r"\b\d{1,3}(?:[.,]\d+)?\s*(?:%|percent|pct)\b", re.IGNORECASE)
_CURRENCY_RE = re.compile(r"\b(?:₹|Rs\.?|USD|EUR|GBP|\$)\s?\d[\d,\.]*\b", re.IGNORECASE)
_ALLCAPS_TICKER = re.compile(r"\b[A-Z]{2,5}\b")
_CAP_SEQ = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){0,3})\b")

_EVENT_KEYWORDS = [
    "earnings", "guidance", "ipo", "dividend", "buyback", "upgrade", "downgrade",
    "merger", "acquisition", "layoff", "restructur", "profit", "loss", "forecast",
]


def extract_percentages(text: str) -> List[str]:
    return [m.group(0) for m in _PERCENT_RE.finditer(text or "")]


def extract_currency_values(text: str) -> List[str]:
    return [m.group(0) for m in _CURRENCY_RE.finditer(text or "")]


def extract_ticker_candidates(text: str) -> List[str]:
    # conservative: return uppercase tokens of length 2-5
    cands = set(m.group(0) for m in _ALLCAPS_TICKER.finditer(text or ""))
    # filter out common short words that happen to be caps (e.g., US, UK)
    return sorted([c for c in cands if len(c) >= 2 and len(c) <= 5 and c.isalpha()])


def extract_company_candidates(text: str, max_results: int = 5) -> List[str]:
    # heuristic: sequences of Titlecase words (2-4 words)
    found = [m.group(1) for m in _CAP_SEQ.finditer(text or "")]
    # Filter out sentences that start a report (e.g., 'For example') by requiring length > 3
    uniq = []
    for f in found:
        if len(uniq) >= max_results:
            break
        if len(f) > 3 and f.lower() not in (u.lower() for u in uniq):
            uniq.append(f)
    return uniq


def extract_events(text: str) -> List[str]:
    t = (text or "").lower()
    out = [kw for kw in _EVENT_KEYWORDS if kw in t]
    return out


def extract_financial_entities(text: str) -> Dict[str, List[str]]:
    """Return a dict with keys: companies, tickers, percentages, currency_values, events."""
    return {
        "companies": extract_company_candidates(text),
        "tickers": extract_ticker_candidates(text),
        "percentages": extract_percentages(text),
        "currency_values": extract_currency_values(text),
        "events": extract_events(text),
    }
