
# News Sentiment (FinBERT via Hugging Face Inference API)

This is a minimal, production-minded starter to collect finance news from **Moneycontrol**, **Financial Times (RSS summaries only)**, **The Block**, and a safe **Google News (Business)** RSS proxy, clean it, filter for stock-market relevance, and score sentiment with **FinBERT** hosted on Hugging Face Inference API. **No model downloads** are required.

> ⚠️ Respect each site's Terms of Service & robots.txt. FT and some publishers are paywalled—this project **only uses their RSS summaries by default**. Scraping paywalled content is out of scope.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
export HF_TOKEN=hf_xxx_your_token_here
python pipeline.py --days 1 --out data/sentiment_latest.csv
```

- Output CSV columns: `source, url, published, title, summary, text, tickers, sentiment_label, sentiment_score`

Note: newer runs also include extracted financial entities to help downstream analysis.
New CSV columns added: `companies, tickers, percentages, currency_values, events` in addition to the previous fields (`sentiment_label`, `sentiment_score`).

If you do not have an `HF_TOKEN` available but want to collect & clean articles without sentiment, set the env var `HF_TOKEN` to an empty string and run — the pipeline will attempt to call the HF API and will error if missing. As a quick workaround you can temporarily comment out the `finbert_infer` call in `pipeline.py` or set `HF_TOKEN` to a valid token from Hugging Face and re-run.

## Design
- **Ingestion:** RSS feeds for Moneycontrol, FT (summaries only), The Block, Google News (Business) as a proxy for Google Finance.
- **Extraction:** `trafilatura` to fetch & extract main text when allowed; otherwise fallback to title/summary.
- **Filtering:** Keep items that look stock-market relevant via keyword heuristics (earnings, guidance, shares, stock, IPO, etc.).
- **Sentiment:** FinBERT (`ProsusAI/finbert`) via Hugging Face Inference API using `HF_TOKEN`.
- **No duplicates:** Simple hash on (source, title).
- **Extensible:** Add more sources under `sources/`.

## Notes on the requested sources
- **Moneycontrol:** Uses public RSS feeds; safe to ingest.
- **Financial Times:** Paywalled; we only use RSS metadata/summary by default.
- **The Block:** Public RSS available.
- **Google Finance:** No official public RSS and scraping can violate TOS. We use **Google News - Business RSS** as a safe proxy for broad market news.

You can later swap in paid/licensed feeds (e.g., GDELT, NewsAPI, Refinitiv) for reliability.

## New options & offline test

The pipeline now supports several command-line options:

- `--no-sentiment`: skip FinBERT calls and store `sentiment_label=skipped`.
- `--mock-sentiment`: set sentiment to neutral (useful for offline testing).
- `--ticker-map PATH`: CSV file mapping Company,Ticker used for fuzzy ticker mapping (default: `data/ticker_mapping.csv`).
- `--no-spacy`: disable spaCy NER (the code will fall back to heuristics).

For a quick offline dry-run that doesn't call HF or spaCy, run the included sample harness:

```bash
python sample_run.py
```

This writes `data/sample_output.csv` using two example articles and mocked sentiment.
