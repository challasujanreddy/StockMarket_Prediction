"""spaCy-backed NER helper with graceful fallback.

This module tries to load a spaCy model on first use. If spaCy or the model
is not installed, functions return empty lists so the rest of the pipeline
can continue using heuristic extraction.
"""
from __future__ import annotations
from typing import List

_nlp = None
_loaded = False


def _ensure_model():
    global _nlp, _loaded
    if _loaded:
        return
    _loaded = True
    try:
        import spacy
        try:
            # prefer an installed small english model
            _nlp = spacy.load("en_core_web_sm")
        except Exception:
            # fall back to a blank English pipeline if model missing
            _nlp = spacy.blank("en")
    except Exception:
        _nlp = None


def extract_orgs(text: str) -> List[str]:
    """Return a list of unique organization names detected by spaCy ORG NER.
    If spaCy or models are not present, returns an empty list.
    """
    _ensure_model()
    if not _nlp or not text:
        return []
    try:
        doc = _nlp(text)
        orgs = []
        seen = set()
        for ent in doc.ents:
            if ent.label_ == "ORG":
                t = ent.text.strip()
                if t and t.lower() not in seen:
                    seen.add(t.lower())
                    orgs.append(t)
        return orgs
    except Exception:
        return []
