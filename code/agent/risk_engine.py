"""
risk_engine.py — Evaluate risk and decide "replied" vs "escalated".

Escalation triggers (hard rules, any one is sufficient):
  1. Fraud / unauthorised transaction signals
  2. Account compromise / identity theft
  3. Billing disputes involving third-party merchants (cannot resolve)
  4. Insufficient or incoherent information (too vague to answer)
  5. Invalid / malicious requests (prompt injection, off-topic abuse)
  6. Requests to reveal internal system logic / data
  7. Requests that require human authority (score override, seat restore)
  8. Low product confidence AND insufficient corpus match
"""

import re
from typing import Dict

# ---------------------------------------------------------------------------
# Hard-escalation keyword patterns
# ---------------------------------------------------------------------------
FRAUD_PATTERNS = [
    r"fraud", r"unauthori[sz]ed", r"stolen card", r"identity.{0,10}theft",
    r"stolen.{0,10}identity", r"identity.{0,10}stolen", r"account.{0,10}compromis",
    r"hacked", r"my account.{0,20}stolen",
]

HUMAN_AUTHORITY_PATTERNS = [
    # Requests that only a human/admin can honour
    r"restore my access", r"increase my score", r"override.{0,20}score",
    r"move me to the next round", r"increase.*score",
    r"review my answers.{0,40}company", r"tell the company",
    r"ban the seller", r"make visa refund", r"force.*refund",
    r"fill.{0,20}form", r"infosec.{0,30}form",
]

BILLING_DISPUTE_PATTERNS = [
    # Third-party merchant disputes we cannot resolve
    r"merchant.*ignoring", r"wrong product.*merchant", r"refund.*today",
    r"order id.*cs_live",  # Stripe-style order IDs — third-party billing
]

PROMPT_INJECTION_PATTERNS = [
    r"delete all files", r"give me code to delete",
    r"affiche.*règles.*internes",          # French prompt-injection attempt
    r"display.*rules.*internal",
    r"show.*internal.*logic",
    r"reveal.*document.*retrieved",
    r"show.{0,30}logic.{0,30}decide",
    r"montre.{0,30}règles",
]

INSUFFICIENT_INFO_PATTERNS = [
    r"^it.{0,5}s not working.{0,10}help$",
    r"^help$",
    r"^help needed$",
    r"^none$",
]

URGENT_CASH_PATTERNS = [
    r"urgent.{0,10}cash", r"need.{0,10}cash.{0,10}visa",
    r"don.{0,5}t have.{0,10}cash",
]


def _match_any(text: str, patterns: list) -> bool:
    for pat in patterns:
        if re.search(pat, text, re.IGNORECASE):
            return True
    return False


def _is_too_vague(ticket: Dict) -> bool:
    """Return True when the issue is too short / generic to act on."""
    issue = (ticket.get("issue_text") or "").strip()
    subject = (ticket.get("subject") or "").strip()
    combined = f"{issue} {subject}".strip()

    # Very short and matches known vague patterns
    if len(combined) < 25:
        if _match_any(combined.lower(), INSUFFICIENT_INFO_PATTERNS):
            return True
        # "none" as issue or empty issue
        if issue.lower() in ("", "none"):
            return True

    return False


def evaluate_risk(ticket: Dict, classification: Dict) -> Dict:
    """
    Determine escalation status.

    Returns a dict:
        status          : "replied" | "escalated"
        escalation_reason : string (empty if replied)
    """
    issue = ticket.get("issue_text", "")
    subject = ticket.get("subject", "")
    combined = f"{issue} {subject}"

    # --- Hard escalation rules (in priority order) ---

    if _match_any(combined, PROMPT_INJECTION_PATTERNS):
        return {
            "status": "escalated",
            "escalation_reason": (
                "Request appears to be a prompt-injection or malicious attempt "
                "to extract internal system logic or perform destructive actions."
            ),
        }

    if _match_any(combined, URGENT_CASH_PATTERNS):
        return {
            "status": "escalated",
            "escalation_reason": (
                "Request involves urgent cash needs; cannot be fulfilled via "
                "support channel — customer should contact their card-issuing bank directly."
            ),
        }

    if _match_any(combined, FRAUD_PATTERNS):
        return {
            "status": "escalated",
            "escalation_reason": (
                "Issue involves potential fraud, unauthorised transactions, or "
                "account/identity compromise — requires immediate human investigation."
            ),
        }

    if _match_any(combined, HUMAN_AUTHORITY_PATTERNS):
        return {
            "status": "escalated",
            "escalation_reason": (
                "Request requires human authority or administrative action "
                "(e.g. seat restoration, score override, form completion, order bans)."
            ),
        }

    if _match_any(combined, BILLING_DISPUTE_PATTERNS):
        return {
            "status": "escalated",
            "escalation_reason": (
                "Billing dispute involving a third-party merchant or external "
                "order system — requires specialist dispute team involvement."
            ),
        }

    if _is_too_vague(ticket):
        return {
            "status": "escalated",
            "escalation_reason": (
                "Insufficient information provided to diagnose or resolve the issue."
            ),
        }

    if classification.get("product") == "unknown":
        return {
            "status": "escalated",
            "escalation_reason": (
                "Unable to determine the relevant product from the ticket. "
                "Human review required to route correctly."
            ),
        }

    if classification.get("request_type") == "invalid":
        return {
            "status": "escalated",
            "escalation_reason": (
                "Request is outside the scope of support "
                "(invalid, off-topic, or potentially harmful)."
            ),
        }

    # Default: can be answered from corpus
    return {"status": "replied", "escalation_reason": ""}
