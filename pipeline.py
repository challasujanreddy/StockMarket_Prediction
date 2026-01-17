
from __future__ import annotations
import argparse, hashlib, csv, time, os, difflib
from bs4 import BeautifulSoup
from utils.extract import extract_main_text, clean_text
from utils.filtering import is_stock_market_related
from utils.sentiment import finbert_infer
from utils.parse import extract_financial_entities
from utils.network import fetch_with_timeout
from utils.ner import extract_orgs

# Sources
from sources.moneycontrol import fetch_items as fetch_mc
from sources.ft import fetch_items as fetch_ft
from sources.theblock import fetch_items as fetch_tb
from sources.google_news_business import fetch_items as fetch_gnb
from sources.cnbc import fetch_items as fetch_cnbc
from sources.nasdaq import fetch_items as fetch_nasdaq
from sources.reuters_feeds import fetch_items as fetch_reuters
from sources.marketwatch import fetch_items as fetch_marketwatch
from sources.investing import fetch_items as fetch_investing
from sources.reddit import fetch_items as fetch_reddit

SOURCES = [
    fetch_mc,
    fetch_ft,
    fetch_tb,
    fetch_gnb,
    fetch_cnbc,
    fetch_nasdaq,
    fetch_reuters,
    fetch_marketwatch,
    fetch_investing,
    fetch_reddit,
]

def hash_key(source: str, title: str) -> str:
    return hashlib.sha256(f"{source}::{title}".encode("utf-8")).hexdigest()

def best_effort_fetch_text(url: str) -> str:
    # Try to fetch article HTML and extract text; fall back to empty
    html = fetch_with_timeout(url)
    text = extract_main_text(url, downloaded=html)
    if not text and html:
        # fallback: try crude soup text (still not great)
        try:
            text = BeautifulSoup(html, "html.parser").get_text(separator=" ")
        except Exception:
            text = ""
    return clean_text(text)

def _load_ticker_map(path: str | None):
    if not path or not os.path.exists(path):
        return {}
    d = {}
    try:
        with open(path, newline="", encoding="utf-8") as f:
            r = csv.reader(f)
            header = next(r, None)
            # if header looks like Company,Ticker skip it
            if header and len(header) >= 2 and "company" in header[0].lower():
                pass
            else:
                # first row was actual data, rewind
                f.seek(0)
                r = csv.reader(f)
            for row in r:
                if not row:
                    continue
                name = row[0].strip()
                tick = row[1].strip() if len(row) > 1 else ""
                if name and tick:
                    d[name.lower()] = tick
    except Exception:
        return {}
    return d


def run(days: int, out: str, use_sentiment: bool = True, mock_sentiment: bool = False, ticker_map: str | None = None, use_spacy: bool = True):
    seen = set()
    # If output exists, load existing hashes to avoid duplicates across runs
    import os, csv
    ticker_map_dict = _load_ticker_map(ticker_map)
    ticker_map_keys = list(ticker_map_dict.keys())

    if os.path.exists(out):
        try:
            with open(out, newline="", encoding="utf-8") as f:
                r = csv.DictReader(f)
                for row in r:
                    key = row.get("source","") + "::" + row.get("title","")
                    import hashlib
                    seen.add(hashlib.sha256(key.encode("utf-8")).hexdigest())
        except (IOError, csv.Error) as e:
            print(f"Warning: Error reading existing output file: {e}")
            # ignore any read errors and start fresh
            pass
            
    rows = []
    for i, src in enumerate(SOURCES):
        source_name = getattr(src, '__name__', 'unknown')
        print(f"\nProcessing source {i+1}/{len(SOURCES)}: {source_name}...")
        source_rows = 0
        
        try:
            for item in src(days=days):
                try:
                    title = clean_text(item.get("title",""))
                    summary = clean_text(item.get("summary",""))
                    url = item.get("url","")
                    published = item.get("published","")
                    source = item.get("source","")
                    
                    if not title:
                        continue
                    h = hash_key(source, title)
                    if h in seen:
                        continue
                    seen.add(h)

                    # Filter early using title+summary
                    if not is_stock_market_related(f"{title} {summary}"):
                        continue

                    text = best_effort_fetch_text(url)
                    # If empty (e.g., paywalled), use title+summary
                    content = text if text else f"{title}. {summary}"
                    if not is_stock_market_related(content):
                        continue

                    # Sentiment (support disabling or mocking)
                    if not use_sentiment:
                        label = "skipped"
                        score = 0.0
                    elif mock_sentiment:
                        label = "neutral"
                        score = 0.0
                    else:
                        try:
                            sent = finbert_infer(content[:1800])
                            label = sent["label"]
                            score = sent["score"]
                        except Exception as e:
                            print(f"Warning: Sentiment error for {url}: {e}")
                            label = "error"
                            score = 0.0

                    # Extract financial entities heuristically + spaCy NER (if available)
                    ents = extract_financial_entities(content)
                    ner_orgs = []
                    if use_spacy:
                        try:
                            from utils.ner import extract_orgs
                            ner_orgs = extract_orgs(content)
                        except Exception as e:
                            print(f"Warning: spaCy NER error: {e}")

                    # combine companies: spaCy orgs first, then heuristics
                    companies = []
                    seen_comp = set()
                    for c in (ner_orgs + ents.get("companies", [])):
                        if not c:
                            continue
                        key = c.strip()
                        if key.lower() in seen_comp:
                            continue
                        seen_comp.add(key.lower())
                        companies.append(key)

                    # map company names to tickers using fuzzy matching against ticker_map_dict
                    mapped = set()
                    for comp in companies:
                        cl = comp.lower()
                        if cl in ticker_map_dict:
                            mapped.add(ticker_map_dict[cl])
                        else:
                            # try fuzzy match on mapping keys
                            m = difflib.get_close_matches(cl, ticker_map_keys, n=1, cutoff=0.75)
                            if m:
                                mapped.add(ticker_map_dict[m[0]])

                    rows.append({
                        "source": source,
                        "url": url,
                        "published": published,
                        "title": title,
                        "summary": summary,
                        "text": content[:4000],
                        "companies": ", ".join(companies),
                        "tickers": ", ".join(ents.get("tickers", [])),
                        "mapped_tickers": ", ".join(sorted(mapped)),
                        "percentages": ", ".join(ents.get("percentages", [])),
                        "currency_values": ", ".join(ents.get("currency_values", [])),
                        "events": ", ".join(ents.get("events", [])),
                        "sentiment_label": label,
                        "sentiment_score": score,
                    })
                    source_rows += 1
                    if source_rows % 5 == 0:
                        print(f"Found {source_rows} articles from {source}...")
                except Exception as e:
                    print(f"Warning: Error processing article from {source_name}: {e}")
                    continue
        except Exception as e:
                    print(f"Warning: Error processing article from {source_name}: {e}")
                    continue

    # write CSV
    if rows:
        import os
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)
    print(f"Saved {len(rows)} rows to {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=1, help="how many days back to fetch (rss clients may ignore)")
    ap.add_argument("--out", type=str, default="data/sentiment_latest.csv")
    ap.add_argument("--no-sentiment", dest="no_sentiment", action="store_true", help="skip calling HF FinBERT; still collects data")
    ap.add_argument("--mock-sentiment", dest="mock_sentiment", action="store_true", help="mock sentiment to neutral for testing")
    ap.add_argument("--ticker-map", dest="ticker_map", type=str, default="data/ticker_mapping.csv", help="path to CSV mapping file Company,Ticker")
    ap.add_argument("--no-spacy", dest="no_spacy", action="store_true", help="disable spaCy NER and use heuristics only")
    args = ap.parse_args()
    run(days=args.days, out=args.out, use_sentiment=not args.no_sentiment, mock_sentiment=args.mock_sentiment, ticker_map=args.ticker_map, use_spacy=not args.no_spacy)
