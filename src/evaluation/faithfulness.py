"""Transparent lexical faithfulness proxy.

This is a diagnostic overlap heuristic, NOT a semantic entailment judge.
Use human review or a separately validated LLM judge for final faithfulness claims.
"""
from __future__ import annotations

import re
from typing import Any

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "he", "her", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "may", "might", "of", "on", "or", "our", "she", "should",
    "that", "the", "their", "them", "there", "these", "they", "this",
    "those", "to", "was", "we", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "would", "you", "your",
}
_ABSTENTION = (
    "i cannot answer this question from the provided documents",
    "i cannot answer",
    "insufficient information",
    "not stated in the provided documents",
)


def _tokens(text: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-z0-9]+", str(text).lower())
        if len(token) > 2 and token not in _STOPWORDS
    }


def faithfulness_proxy(answer: str, evidence: str) -> dict[str, Any]:
    """Score answer-claim lexical overlap with retrieved evidence.

    Each sentence is considered a claim. A claim is lexically supported when
    at least 25% of its non-stopword terms occur in the retrieved evidence.
    The aggregate is the proportion of claims passing that heuristic.
    """
    answer = str(answer or "").strip()
    evidence = str(evidence or "").strip()
    normalized = re.sub(r"\s+", " ", answer.lower())
    if not answer or any(marker in normalized for marker in _ABSTENTION):
        return {
            "faithfulness_proxy": None,
            "supported_claim_ratio": None,
            "claim_count": 0,
            "supported_claim_count": 0,
            "faithfulness_method": "lexical_overlap_proxy",
        }

    claims = [
        sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", answer)
        if _tokens(sentence)
    ]
    evidence_terms = _tokens(evidence)
    supported = 0
    for claim in claims:
        terms = _tokens(claim)
        overlap = len(terms & evidence_terms) / max(1, len(terms))
        supported += int(overlap >= 0.25)

    ratio = supported / len(claims) if claims else 0.0
    return {
        "faithfulness_proxy": round(ratio, 4),
        "supported_claim_ratio": round(ratio, 4),
        "claim_count": len(claims),
        "supported_claim_count": supported,
        "faithfulness_method": "lexical_overlap_proxy",
    }
