"""
justification.py — Generate structured, factual justification text.

Explains:
  1. Why product_area was selected (keyword evidence).
  2. Why request_type was selected.
  3. Why the ticket was replied to or escalated.

The LLM is used to rewrite the structured justification into natural,
readable prose. If the LLM is unavailable, rule-based text is returned.
All justifications are grounded in classifier/risk outputs — no invented rationale.
"""

import logging
from typing import Dict, Optional

from agent.llm_client import generate_completion

logger = logging.getLogger("triage.justification")

# ---------------------------------------------------------------------------
# System prompt for LLM justification rewriting
# ---------------------------------------------------------------------------
JUSTIFICATION_SYSTEM_PROMPT = (
    "You are a support triage system generating internal justification notes. "
    "Rewrite the provided triage facts into a single, structured paragraph "
    "using this exact format:\n"
    "  'Classified as <product_area> because <reason>. "
    "Request type identified as <request_type> because <reason>. "
    "This was <replied/escalated> because <reason>.'\n"
    "Use clear, professional language. Do NOT add information not present in the facts. "
    "Keep the output to 2–3 sentences."
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_justification(
    ticket: Dict,
    classification: Dict,
    risk: Dict,
) -> str:
    """
    Compose a structured, LLM-polished justification paragraph.

    Parameters
    ----------
    ticket         : raw ticket dict (issue_text, subject, company)
    classification : output of classifier.classify()
    risk           : output of risk_engine.evaluate_risk()

    Returns
    -------
    Human-readable justification string.
    """
    product_area = classification.get("product_area", "general")
    request_type = classification.get("request_type", "product_issue")
    confidence   = classification.get("confidence", 0.0)
    status       = risk.get("status", "escalated")
    esc_reason   = risk.get("escalation_reason", "")

    # Build structured facts for the LLM prompt
    area_reason  = _area_rationale(classification.get("product", "unknown"), product_area, ticket)
    type_reason  = _type_rationale(request_type, ticket)
    status_reason = (
        esc_reason or "Issue requires human review."
        if status == "escalated"
        else f"Corpus retrieval succeeded with {confidence:.0%} classification confidence."
    )

    facts = (
        f"product_area: {product_area}\n"
        f"area_reason: {area_reason}\n"
        f"request_type: {request_type}\n"
        f"type_reason: {type_reason}\n"
        f"status: {status}\n"
        f"status_reason: {status_reason}"
    )

    # Attempt LLM rewrite for better readability
    llm_justification = _call_llm_for_justification(facts, product_area, request_type, status)

    if llm_justification:
        logger.debug("LLM justification generated for area: %s", product_area)
        return llm_justification

    # Fallback: rule-based structured text
    logger.info("LLM unavailable — using rule-based justification.")
    return _rule_based_justification(
        product_area, request_type, status, area_reason, type_reason,
        status_reason, confidence
    )


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def _call_llm_for_justification(
    facts: str,
    product_area: str,
    request_type: str,
    status: str,
) -> Optional[str]:
    """Prompt the LLM to produce a clean justification paragraph."""
    user_prompt = (
        f"Triage facts to rewrite:\n{facts}\n\n"
        f"Required format: "
        f"'Classified as {product_area} because... "
        f"Request type identified as {request_type}. "
        f"This was {status} because...'"
    )
    return generate_completion(JUSTIFICATION_SYSTEM_PROMPT, user_prompt)


# ---------------------------------------------------------------------------
# Fallback: rule-based structured justification
# ---------------------------------------------------------------------------

def _rule_based_justification(
    product_area: str,
    request_type: str,
    status: str,
    area_reason: str,
    type_reason: str,
    status_reason: str,
    confidence: float,
) -> str:
    """Return a deterministic structured justification string."""
    area_label   = product_area.replace("_", " ")
    type_label   = request_type.replace("_", " ")

    parts = [
        f"Classified as {area_label} because {area_reason.lower().rstrip('.')}.",
        f"Request type identified as {type_label}: {type_reason.lower().rstrip('.')}.",
    ]

    if status == "escalated":
        parts.append(f"This was escalated because {status_reason.lower().rstrip('.')}.")
    else:
        parts.append(
            f"This was replied to using corpus-grounded information "
            f"(classification confidence: {confidence:.0%})."
        )

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Area / type rationale lookup tables
# ---------------------------------------------------------------------------

def _area_rationale(product: str, area: str, ticket: Dict) -> str:
    """Return a one-sentence explanation of why this product_area was chosen."""
    AREA_EXPLANATIONS = {
        # Visa
        "fraud_and_security":
            "Issue contains fraud or security-related keywords (e.g. fraud, unauthorised, identity theft).",
        "dispute_resolution":
            "Issue references a transaction dispute, wrong product, or refund demand.",
        "card_rules_and_fees":
            "Issue relates to card usage rules, minimum spend requirements, or fees.",
        "travel_support":
            "Issue involves travel, a blocked card abroad, or exchange rates.",
        "travellers_cheques":
            "Issue mentions travellers cheques.",
        "account_and_card":
            "Issue relates to general card or account management.",
        # HackerRank
        "test_integrity":
            "Issue involves plagiarism, proctoring, or assessment integrity signals.",
        "assessment_scoring":
            "Issue concerns assessment scores, grading, or score disputes.",
        "interview_management":
            "Issue involves conducting or managing a HackerRank interview session.",
        "test_management":
            "Issue relates to test creation, settings, submissions, or invite management.",
        "user_and_team_mgmt":
            "Issue involves adding, removing, or managing users/team members.",
        "subscription_billing":
            "Issue concerns subscription, billing, payment, or refund.",
        "integrations":
            "Issue relates to an ATS or third-party integration with HackerRank.",
        "certifications":
            "Issue concerns a HackerRank certificate or certification.",
        "resume_and_career":
            "Issue involves resume builder, job search, or career features.",
        "platform_issues":
            "Issue reports a platform error, outage, or functional failure.",
        "account_management":
            "Issue involves account settings, login, or password management.",
        "hiring_process":
            "Issue relates to using HackerRank in a hiring or recruitment workflow.",
        # Claude
        "security_and_compliance":
            "Issue mentions a security vulnerability, bug bounty, or compromised credential.",
        "api_and_console":
            "Issue concerns the Claude API, Console, API keys, or rate limits.",
        "billing_and_plans":
            "Issue involves billing, invoice, plan subscription, or payment.",
        "access_and_account":
            "Issue relates to workspace access, seat management, or account login.",
        "data_and_privacy":
            "Issue concerns data use, web crawling, privacy policy, or personal data.",
        "education_and_lti":
            "Issue involves Claude for Education, LTI keys, or university/classroom setup.",
        "model_and_features":
            "Issue relates to Claude model behaviour, prompting, or product features.",
        "amazon_bedrock":
            "Issue references Amazon Bedrock or AWS integration with Claude.",
        # Fallback
        "general":
            "Product could not be reliably determined from the ticket content.",
    }
    return AREA_EXPLANATIONS.get(area, f"Area '{area}' selected based on ticket keywords.")


def _type_rationale(request_type: str, ticket: Dict) -> str:
    """Return a one-sentence explanation of why this request_type was chosen."""
    TYPE_EXPLANATIONS = {
        "bug":
            "Classified as 'bug' because the issue describes a functional failure, "
            "error, or system not working as expected.",
        "feature_request":
            "Classified as 'feature_request' because the ticket requests new "
            "functionality or an enhancement.",
        "product_issue":
            "Classified as 'product_issue' because the ticket describes a usage "
            "problem or general support query without indicating a technical crash.",
        "invalid":
            "Classified as 'invalid' because the request is outside the scope of "
            "support, potentially harmful, or does not contain actionable information.",
    }
    return TYPE_EXPLANATIONS.get(request_type, f"Type '{request_type}' assigned by rule.")
