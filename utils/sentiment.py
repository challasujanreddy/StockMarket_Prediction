# utils/sentiment.py
from __future__ import annotations
import os
import re
import time
import requests
from typing import Optional, List, Dict, Any
from config import HF_TOKEN, HF_MODEL_CANDIDATES, USER_AGENT, TIMEOUT

HF_ROUTER_BASE = "https://router.huggingface.co/hf-inference/models/"

# --------- helpers ---------
_CTL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")

def clean_for_inference(text: str, max_len: int = 4000) -> str:
    """Remove control chars, collapse whitespace, cap length."""
    if not text:
        return ""
    # remove control chars (incl. NUL) that can trigger 400s
    text = _CTL_RE.sub(" ", text)
    # collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # hard cap
    if len(text) > max_len:
        text = text[:max_len]
    return text

def _build_headers(token: str) -> dict:
    token = (token or "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN not set. Export HF_TOKEN or load it from .env.")
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
        "X-Wait-For-Model": "true",
    }

def _normalize_probs(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, list):
        if raw and isinstance(raw[0], list):
            return raw[0]
        return raw
    if isinstance(raw, dict):
        return [raw]
    return []

def _coerce_label(label: str) -> str:
    lab = (label or "").lower()
    if "pos" in lab or lab in {"bullish", "good"}:
        return "positive"
    if "neg" in lab or lab in {"bearish", "bad"}:
        return "negative"
    return "neutral"

def _reduce(probs: List[Dict[str, Any]]) -> Dict[str, Any]:
    scores = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
    for d in probs or []:
        if not isinstance(d, dict): 
            continue
        lab = _coerce_label(d.get("label", ""))
        try:
            sc = float(d.get("score", 0.0))
        except Exception:
            sc = 0.0
        # take max per label
        if sc > scores[lab]:
            scores[lab] = sc
    pos, neg = scores["positive"], scores["negative"]
    score = (pos - neg) if (pos > 0 or neg > 0) else 0.0  # [-1, 1]
    label = max(scores, key=scores.get)
    return {"label": label, "score": score}

# cache the first working endpoint we find
_WORKING_ENDPOINT: Optional[str] = None
_WORKING_MODEL: Optional[str] = None

def _discover_endpoint(headers: dict, candidates: List[str], timeout: int = 12) -> Optional[str]:
    """Return the first candidate that answers 200 to a tiny probe."""
    global _WORKING_MODEL
    probe_payload = {"inputs": "ping"}
    for model in candidates:
        url = HF_ROUTER_BASE + model
        try:
            r = requests.post(url, headers=headers, json=probe_payload, timeout=timeout)
            if r.status_code == 200:
                _WORKING_MODEL = model
                return url
            # 401/403: token/permission issue -> bubble up
            if r.status_code in (401, 403):
                raise RuntimeError(f"HF auth error {r.status_code} for model {model}: {r.text[:200]}")
            # 404/410: model not served -> try next; others: also try next
        except requests.RequestException:
            pass
    return None

def _post_with_adaptive_payload(url: str, headers: dict, text: str, timeout: int, retries: int):
    """
    Post with two payload variants to dodge 400s:
      1) {"inputs": "<str>"}
      2) {"inputs": ["<str>"]}
    Retries on 429/5xx with backoff. 404/410 -> raise to trigger fallback model.
    """
    last_err: Optional[Exception] = None
    payloads = [
        {"inputs": text},        # variant A: string
        {"inputs": [text]},      # variant B: list[str]
    ]
    for payload in payloads:
        for attempt in range(retries):
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=timeout)
                status = r.status_code
                if status == 200:
                    return r.json()
                if status in (404, 410):
                    # hard fail for this model/endpoint
                    r.raise_for_status()
                if status == 400:
                    # try the other payload shape (or give up if already tried both)
                    last_err = requests.HTTPError(f"400 Bad Request: {r.text[:200]}")
                    break  # switch to next payload variant
                if status == 429 or status >= 500:
                    # transient -> backoff and retry same payload
                    time.sleep(0.6 * (2 ** attempt))
                    continue
                # other codes -> treat as error and try next payload
                last_err = requests.HTTPError(f"{status}: {r.text[:200]}")
                break
            except requests.exceptions.RequestException as e:
                last_err = e
                time.sleep(0.6 * (2 ** attempt))
                continue
        # go to next payload variant
    if last_err:
        raise last_err
    raise RuntimeError("Unknown inference error")

def finbert_infer(text: str, token: Optional[str] = None, retries: int = 3) -> dict:
    """
    Returns only: {"label": "positive|negative|neutral", "score": float in [-1,1]}
    """
    token = (token or HF_TOKEN or "").strip()
    headers = _build_headers(token)

    # sanitize content early; empty -> neutral
    text = clean_for_inference(text)
    if not text:
        return {"label": "neutral", "score": 0.0}

    global _WORKING_ENDPOINT
    if not _WORKING_ENDPOINT:
        ep = _discover_endpoint(headers, HF_MODEL_CANDIDATES)
        if not ep:
            raise RuntimeError(
                "No working HF inference endpoints found. "
                "Check HF_TOKEN and ensure at least one model is enabled for Inference API."
            )
        _WORKING_ENDPOINT = ep

    try:
        raw = _post_with_adaptive_payload(_WORKING_ENDPOINT, headers, text, TIMEOUT, retries)
    except requests.exceptions.HTTPError as e:
        # If current model rejects (404/410/400), try rediscovery/fallback once
        ep = _discover_endpoint(headers, HF_MODEL_CANDIDATES)
        if not ep:
            raise RuntimeError(f"Inference failed and no fallback available: {e}")
        _WORKING_ENDPOINT = ep
        raw = _post_with_adaptive_payload(_WORKING_ENDPOINT, headers, text, TIMEOUT, retries)

    probs = _normalize_probs(raw)
    return _reduce(probs)

def finbert_infer_batch(texts: List[str], token: Optional[str] = None, retries: int = 3) -> List[dict]:
    """
    Batched version – returns list of {"label": "...", "score": float}
    Uses list payload; falls back to per-item if needed.
    """
    token = (token or HF_TOKEN or "").strip()
    headers = _build_headers(token)

    # clean and short-circuit empties
    clean_texts = [clean_for_inference(t) for t in texts]
    if not any(clean_texts):
        return [{"label": "neutral", "score": 0.0} for _ in texts]

    global _WORKING_ENDPOINT
    if not _WORKING_ENDPOINT:
        ep = _discover_endpoint(headers, HF_MODEL_CANDIDATES)
        if not ep:
            raise RuntimeError("No working HF inference endpoints found for batch inference.")
        _WORKING_ENDPOINT = ep

    # Try batch payload first
    try:
        raw = _post_with_adaptive_payload(
            _WORKING_ENDPOINT, headers, "\n".join(clean_texts), TIMEOUT, retries
        )
        # Some models don't support mixed text in one string; if shape looks like single result, per-item fallback:
        if not isinstance(raw, list) or (raw and isinstance(raw[0], dict)):
            # per-item fallback
            raise requests.exceptions.HTTPError("Batch shape not supported; using item-wise calls.")
        results = []
        for item in raw:
            probs = _normalize_probs(item)
            results.append(_reduce(probs))
        return results
    except Exception:
        # Per-item fallback (more API calls, but robust)
        outs = []
        for t in clean_texts:
            if not t:
                outs.append({"label": "neutral", "score": 0.0})
                continue
            try:
                r = _post_with_adaptive_payload(_WORKING_ENDPOINT, headers, t, TIMEOUT, retries)
            except Exception:
                ep = _discover_endpoint(headers, HF_MODEL_CANDIDATES)
                if not ep:
                    outs.append({"label": "neutral", "score": 0.0})
                    continue
                _WORKING_ENDPOINT = ep
                r = _post_with_adaptive_payload(_WORKING_ENDPOINT, headers, t, TIMEOUT, retries)
            probs = _normalize_probs(r)
            outs.append(_reduce(probs))
        return outs
