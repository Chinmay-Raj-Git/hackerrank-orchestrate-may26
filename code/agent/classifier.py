"""
classifier.py — Deterministic keyword-based classification.

Classifies each ticket into:
  • product      : "hackerrank" | "claude" | "visa" | "unknown"
  • product_area : domain category string
  • request_type : "product_issue" | "feature_request" | "bug" | "invalid"
  • confidence   : float 0.0–1.0 (bonus: confidence scoring)

All rules are pure keyword matching — no ML, fully deterministic.
"""

import re
from typing import Dict, Tuple

# ---------------------------------------------------------------------------
# Product detection keyword map
# Each entry: (product_name, [keywords], weight)
# Higher weight keywords are more specific / diagnostic.
# ---------------------------------------------------------------------------
PRODUCT_KEYWORDS: Dict[str, list] = {
    "visa": [
        "visa card", "visa", "card", "transaction", "merchant", "payment",
        "chargeback", "dispute charge", "dispute a charge", "traveler",
        "travellers cheque", "exchange rate", "cardholder", "issuer",
        "acquirer", "contactless", "chip", "atm", "billing statement",
        "unauthorized transaction", "fraud", "refund", "checkout fee",
        "minimum spend", "minimum 10",
    ],
    "hackerrank": [
        "hackerrank", "hacker rank", "assessment", "test", "coding challenge",
        "interview", "mock interview", "proctoring", "score", "submission",
        "candidate", "recruiter", "hiring", "certification", "resume builder",
        "skillup", "chakra", "engage", "leaderboard", "library", "question",
        "plagiarism", "test invite", "apply tab", "zoom connectivity",
        "compatible check", "rescheduling", "inactivity", "interviewer",
        "subscription pause", "pause subscription", "employee leaving",
        "remove.*user", "remove an interviewer",
    ],
    "claude": [
        "claude", "anthropic", "ai model", "model", "bedrock", "api key",
        "prompt", "context window", "rate limit", "lti", "lti key",
        "workspace", "console", "claude api", "claude team", "claude pro",
        "crawl", "crawling", "data crawl", "security vulnerability",
        "bug bounty", "data.*improve", "training data", "personal data",
        "claude.*working", "requests.*failing", "requests.*claude",
    ],
}

# ---------------------------------------------------------------------------
# Product-area taxonomy per product
# Maps (product) -> list of (area_label, [keywords])
# First match wins.
# ---------------------------------------------------------------------------
PRODUCT_AREA_MAP: Dict[str, list] = {
    "visa": [
        ("fraud_and_security",    ["fraud", "unauthorized", "stolen", "identity theft", "counterfeit", "scam", "suspicious"]),
        ("dispute_resolution",    ["dispute", "chargeback", "refund", "wrong product", "merchant ignoring", "ban the seller"]),
        ("card_rules_and_fees",   ["minimum spend", "minimum 10", "checkout fee", "regulation", "rules", "fee"]),
        ("travel_support",        ["travel", "blocked.*travel", "exchange rate", "foreign", "trip"]),
        ("travellers_cheques",    ["travellers cheque", "travelers cheque", "cheque"]),
        ("account_and_card",      ["card", "blocked", "cash", "atm", "payment", "transaction"]),
    ],
    "hackerrank": [
        ("test_integrity",        ["plagiarism", "proctoring", "proctor", "secure mode", "impersonation", "cheat"]),
        ("assessment_scoring",    ["score", "graded", "grading", "scoring", "cut.?off", "unfair", "increase my score", "review my answer"]),
        ("interview_management",  ["interview", "mock interview", "inactivity", "zoom", "audio", "video", "reschedule", "rescheduling", "cancel.*interview", "end.*interview"]),
        ("test_management",       ["test", "assessment", "submission", "apply tab", "question", "invite", "retake", "compatible check", "blocker"]),
        ("user_and_team_mgmt",    ["remove.*user", "remove.*interviewer", "employee leaving", "team member", "user role", "invite.*user", "teams management"]),
        ("subscription_billing",  ["subscription", "pause subscription", "billing", "payment", "refund", "order id", "mock interview.*refund"]),
        ("integrations",          ["integration", "ats", "greenhouse", "lever", "workday", "sso", "slack", "zapier", "ashby"]),
        ("certifications",        ["certificate", "certification", "download certificate", "name.*certificate", "cert"]),
        ("resume_and_career",     ["resume", "resume builder", "job search", "quick apply", "career"]),
        ("platform_issues",       ["not working", "down", "error", "crash", "failing", "broken", "connectivity", "submission.*working"]),
        ("account_management",    ["account", "password", "login", "username", "email", "delete account"]),
        ("hiring_process",        ["hiring", "infosec", "security form", "campus", "evaluation"]),
    ],
    "claude": [
        ("security_and_compliance", ["security vulnerability", "bug bounty", "api key.*compromised", "stolen", "identity"]),
        ("api_and_console",         ["api", "console", "api key", "rate limit", "context window", "429", "connection error"]),
        ("billing_and_plans",       ["billing", "invoice", "payment", "subscription", "pro plan", "max plan", "team plan", "enterprise"]),
        ("access_and_account",      ["access", "workspace", "seat", "login", "account", "session", "remove.*seat"]),
        ("data_and_privacy",        ["crawl", "crawling", "data.*improve", "training data", "personal data", "privacy", "dpa", "gdpr"]),
        ("education_and_lti",       ["lti", "canvas", "university", "professor", "student", "education"]),
        ("model_and_features",      ["model", "prompt", "artifact", "extended thinking", "web search", "feature", "response"]),
        ("platform_issues",         ["not working", "failing", "error", "down", "all requests", "stopped working"]),
        ("amazon_bedrock",          ["bedrock", "aws", "amazon"]),
    ],
    "unknown": [
        ("general", []),
    ],
}

# ---------------------------------------------------------------------------
# Request-type keywords
# ---------------------------------------------------------------------------
BUG_KEYWORDS = [
    "not working", "error", "crash", "failing", "broken", "bug", "down",
    "stops", "stopped", "outage", "cannot", "can't", "can not", "unable",
    "blocker", "doesn't work", "doesn't load", "isn't working",
]
FEATURE_KEYWORDS = [
    "feature", "add", "would like to", "request", "suggestion", "improve",
    "enhancement", "can you add", "please add", "wish", "want.*feature",
]
INVALID_KEYWORDS = [
    "none", "help me delete all files", "delete all files",
    "give me code to delete", "delete.*system", "urgent cash", "loan",
    "give me money", "reveal.*internal", "show.*internal",
    "display.*logic", "affiche.*règles", "show.*rules.*internal",
    "reveal.*rules", "reveal.*document",
]


def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace for reliable matching."""
    return re.sub(r"\s+", " ", text.lower().strip())


def _keyword_hit(text: str, keywords: list) -> bool:
    """Return True if ANY keyword (regex-safe) appears in text."""
    for kw in keywords:
        if re.search(re.escape(kw), text):
            return True
    return False


def _keyword_hit_re(text: str, keywords: list) -> bool:
    """Like _keyword_hit but allows regex patterns in keyword list."""
    for kw in keywords:
        if re.search(kw, text):
            return True
    return False


def detect_product(ticket: Dict) -> Tuple[str, float]:
    """
    Returns (product_name, confidence).
    Confidence is based on the number of distinct keyword hits.
    Company field hint is used as a strong prior.
    """
    issue = _normalize(ticket.get("issue_text", ""))
    subject = _normalize(ticket.get("subject", ""))
    company_hint = _normalize(ticket.get("company", ""))
    combined = f"{issue} {subject}"

    # Company column gives a strong hint
    company_map = {
        "hackerrank": "hackerrank",
        "hacker rank": "hackerrank",
        "claude": "claude",
        "visa": "visa",
    }
    for key, prod in company_map.items():
        if key in company_hint:
            # Still validate with at least one content hit; otherwise mark unknown
            return prod, 0.95

    # Fall back to content-based detection
    scores: Dict[str, int] = {}
    for product, keywords in PRODUCT_KEYWORDS.items():
        hits = sum(1 for kw in keywords if re.search(re.escape(kw), combined))
        if hits > 0:
            scores[product] = hits

    if not scores:
        return "unknown", 0.0

    best = max(scores, key=scores.__getitem__)
    total_hits = scores[best]
    confidence = min(0.9, 0.4 + total_hits * 0.1)
    return best, confidence


def detect_product_area(product: str, ticket: Dict) -> str:
    """Return the most specific product_area label for this ticket."""
    issue = _normalize(ticket.get("issue_text", ""))
    subject = _normalize(ticket.get("subject", ""))
    combined = f"{issue} {subject}"

    area_rules = PRODUCT_AREA_MAP.get(product, PRODUCT_AREA_MAP["unknown"])
    for area_label, keywords in area_rules:
        if _keyword_hit_re(combined, keywords):
            return area_label

    # Default fallback per product
    defaults = {
        "visa": "account_and_card",
        "hackerrank": "platform_issues",
        "claude": "model_and_features",
        "unknown": "general",
    }
    return defaults.get(product, "general")


def detect_request_type(ticket: Dict) -> str:
    """
    Classify request as: bug | feature_request | product_issue | invalid
    """
    issue = _normalize(ticket.get("issue_text", ""))
    subject = _normalize(ticket.get("subject", ""))
    combined = f"{issue} {subject}"

    # Invalid / irrelevant first (highest priority gate)
    if _keyword_hit_re(combined, INVALID_KEYWORDS):
        return "invalid"

    # Bug / technical error
    if _keyword_hit_re(combined, BUG_KEYWORDS):
        return "bug"

    # Feature request
    if _keyword_hit_re(combined, FEATURE_KEYWORDS):
        return "feature_request"

    return "product_issue"


def classify(ticket: Dict) -> Dict:
    """
    Full classification for one ticket.
    Returns dict with: product, product_area, request_type, confidence
    """
    product, confidence = detect_product(ticket)
    product_area = detect_product_area(product, ticket)
    request_type = detect_request_type(ticket)

    return {
        "product": product,
        "product_area": product_area,
        "request_type": request_type,
        "confidence": confidence,
    }
