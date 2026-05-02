"""
retriever.py — Keyword-based local corpus retriever.

Searches ONLY within the product-specific subfolder under data/.
Returns ranked text snippets from matching documents.

Design:
  - TF-style scoring: count of query-term hits per paragraph.
  - Pluggable interface: swap retrieve() for a vector-search backend
    by replacing the implementation while keeping the same signature.
"""

import os
import re
from typing import List, Tuple

# Root of the data corpus (relative to this file → ../../data)
_CODE_DIR = os.path.dirname(__file__)
CORPUS_ROOT = os.path.abspath(os.path.join(_CODE_DIR, "..", "..", "data"))

# Maximum characters per snippet returned to the generator
SNIPPET_MAX_CHARS = 600

# Number of top snippets to return
TOP_K = 5


def _product_data_dir(product: str) -> str:
    """Resolve the corpus directory for a given product."""
    mapping = {
        "hackerrank": os.path.join(CORPUS_ROOT, "hackerrank"),
        "claude":     os.path.join(CORPUS_ROOT, "claude"),
        "visa":       os.path.join(CORPUS_ROOT, "visa"),
    }
    return mapping.get(product, CORPUS_ROOT)


def _walk_corpus(data_dir: str) -> List[Tuple[str, str]]:
    """
    Yield (filepath, content) for every .md and .txt file under data_dir.
    Skips files that are unreadable.
    """
    docs = []
    for root, _, files in os.walk(data_dir):
        for fname in files:
            if fname.endswith((".md", ".txt")):
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, encoding="utf-8", errors="replace") as f:
                        docs.append((fpath, f.read()))
                except OSError:
                    pass
    return docs


def _extract_query_terms(text: str) -> List[str]:
    """
    Tokenise issue text into meaningful query terms.
    Strips stopwords and very short tokens.
    """
    STOPWORDS = {
        "i", "me", "my", "we", "our", "the", "a", "an", "is", "are",
        "was", "were", "to", "of", "in", "on", "at", "for", "and",
        "or", "but", "not", "it", "its", "this", "that", "with",
        "have", "has", "had", "do", "does", "did", "be", "been",
        "being", "can", "could", "will", "would", "should", "may",
        "might", "shall", "from", "by", "as", "into", "through",
        "please", "hi", "hello", "dear", "thank", "thanks",
    }
    tokens = re.findall(r"\b[a-z]{3,}\b", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def _score_paragraph(paragraph: str, terms: List[str]) -> int:
    """Count how many query terms appear in a paragraph (case-insensitive)."""
    low = paragraph.lower()
    return sum(1 for t in terms if t in low)


def _is_junk_paragraph(para: str) -> bool:
    """
    Return True for paragraphs that are navigation lists, HTML tables,
    or otherwise not useful as a customer response snippet.
    """
    # HTML table blobs
    if "<table" in para or "<colgroup" in para:
        return True
    # Pure link/bullet lists with no prose (> 60% lines are bullets)
    lines = [l.strip() for l in para.splitlines() if l.strip()]
    if not lines:
        return True
    bullet_lines = sum(1 for l in lines if l.startswith(("•", "-", "*", "#")))
    if len(lines) > 2 and bullet_lines / len(lines) > 0.7:
        return True
    # Very short / single-word paragraphs
    if len(para.strip()) < 40:
        return True
    return False


def _score_document(content: str, terms: List[str]) -> Tuple[int, str]:
    """
    Score a document by splitting into paragraphs and returning the best
    paragraph snippet together with its score.
    """
    # Strip YAML front-matter
    content = re.sub(r"^---.*?---\s*", "", content, flags=re.DOTALL)

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", content) if p.strip()]
    if not paragraphs:
        return 0, ""

    best_score = 0
    best_para = ""
    for para in paragraphs:
        if _is_junk_paragraph(para):
            continue
        score = _score_paragraph(para, terms)
        if score > best_score:
            best_score = score
            best_para = para

    return best_score, best_para


def retrieve(product: str, issue_text: str, top_k: int = TOP_K) -> List[str]:
    """
    Public interface — retrieve top_k relevant snippets from the corpus.

    Parameters
    ----------
    product    : "hackerrank" | "claude" | "visa"
    issue_text : raw ticket text
    top_k      : number of snippets to return

    Returns
    -------
    List of snippet strings, best-first. Empty list if no match found.

    Pluggability note
    -----------------
    To swap in a vector retriever, replace the body of this function while
    keeping the signature identical. The rest of the pipeline is unaffected.
    """
    data_dir = _product_data_dir(product)
    if not os.path.isdir(data_dir):
        return []

    terms = _extract_query_terms(issue_text)
    if not terms:
        return []

    docs = _walk_corpus(data_dir)
    scored: List[Tuple[int, str, str]] = []  # (score, snippet, filepath)

    for fpath, content in docs:
        score, snippet = _score_document(content, terms)
        if score > 0 and snippet:
            scored.append((score, snippet, fpath))

    # Sort descending by score
    scored.sort(key=lambda x: x[0], reverse=True)

    # Return top-k trimmed snippets
    results = []
    for score, snippet, _ in scored[:top_k]:
        trimmed = snippet[:SNIPPET_MAX_CHARS]
        if len(snippet) > SNIPPET_MAX_CHARS:
            trimmed += "…"
        results.append(trimmed)

    return results
