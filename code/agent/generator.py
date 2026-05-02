"""
generator.py — Response generator grounded exclusively in corpus snippets.

Rules:
  • "escalated" tickets → strong, user-friendly escalation message (no LLM).
  • "replied" tickets   → LLM rewrites the top 1–2 retrieved snippets into a
                          clear, actionable response for the customer.
  • LLM is ONLY a language quality layer — it cannot add new facts.
  • If retrieval is weak/empty → escalate rather than hallucinate.
  • If the LLM call fails → fall back to cleaned plain-text from snippets.
"""

import re
import logging
from typing import List, Optional

from agent.llm_client import generate_completion

logger = logging.getLogger("triage.generator")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Shown for every escalated ticket (no LLM involved)
ESCALATION_RESPONSE = (
    "This issue involves sensitive information or requires account-specific "
    "investigation. It has been escalated to our support team for further assistance."
)

# Minimum snippets needed to attempt a corpus-grounded reply
MIN_SNIPPETS_FOR_REPLY = 1

# Truncation limit per snippet before sending to LLM (characters)
SNIPPET_CHAR_LIMIT = 400

# ---------------------------------------------------------------------------
# System prompt — strict grounding constraint for the LLM
# ---------------------------------------------------------------------------
RESPONSE_SYSTEM_PROMPT = (
    "You are a customer support assistant. "
    "Your ONLY job is to rewrite the provided support context into a clear, "
    "concise, and helpful response for the customer. "
    "Do NOT add any information that is not present in the context. "
    "Do NOT hallucinate policies, features, or procedures. "
    "If the context does not fully address the issue, say so politely and "
    "suggest the customer contact support directly. "
    "Format: 2–4 short sentences followed by up to 3 bullet-point steps if relevant. "
    "Keep your reply under 200 words."
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_response(
    status: str,
    snippets: List[str],
    product_area: str,
    issue_text: str = "",
    llm_used_flag: Optional[List[bool]] = None,
) -> str:
    """
    Generate the final customer-facing response.

    Parameters
    ----------
    status         : "replied" | "escalated"
    snippets       : corpus snippets retrieved for this ticket
    product_area   : used for area-specific intro framing
    issue_text     : original customer issue text (included in LLM prompt)
    llm_used_flag  : optional single-element list; set to [True] if LLM was used
                     (allows the pipeline to log this without a return-value change)

    Returns
    -------
    Response string — LLM-polished corpus text, plain fallback, or escalation.
    """
    if status == "escalated":
        return ESCALATION_RESPONSE

    if len(snippets) < MIN_SNIPPETS_FOR_REPLY:
        # Cannot answer without corpus evidence — escalate rather than guess
        return ESCALATION_RESPONSE

    # Truncate and select the top 2 snippets for the LLM prompt
    top_snippets = [_truncate(s, SNIPPET_CHAR_LIMIT) for s in snippets[:2]]
    context_block = _format_context(top_snippets)

    # Attempt LLM-polished response
    llm_reply = _call_llm_for_response(issue_text, context_block, product_area)

    if llm_reply:
        logger.debug("LLM response generated successfully for area: %s", product_area)
        if llm_used_flag is not None:
            llm_used_flag.append(True)
        return llm_reply

    # Fallback: clean and format the raw snippets ourselves
    logger.info("LLM unavailable — using plain-text fallback for area: %s", product_area)
    return _plain_fallback(top_snippets, product_area)


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def _call_llm_for_response(
    issue_text: str,
    context_block: str,
    product_area: str,
) -> Optional[str]:
    """Build the user prompt and call the LLM. Returns None on failure."""
    area_label = product_area.replace("_", " ").title()

    user_prompt = (
        f"Customer issue ({area_label}):\n"
        f"{issue_text.strip() or 'No issue text provided.'}\n\n"
        f"Support context (use ONLY this to answer):\n"
        f"{context_block}\n\n"
        "Write a clear, concise, actionable response for the customer based "
        "solely on the context above."
    )

    return generate_completion(RESPONSE_SYSTEM_PROMPT, user_prompt)


# ---------------------------------------------------------------------------
# Plain-text fallback (no LLM)
# ---------------------------------------------------------------------------

def _plain_fallback(snippets: List[str], product_area: str) -> str:
    """Clean and format raw snippets when the LLM is unavailable."""
    intro = _area_intro(product_area)
    cleaned = [_clean_markdown(s) for s in snippets]
    body = "\n\n".join(cleaned)
    return f"{intro}\n\n{body}"[:1800]


def _clean_markdown(text: str) -> str:
    """Strip markdown artefacts from a corpus snippet."""
    text = re.sub(r"#+\s+", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)
    text = re.sub(r"_{1,2}([^_]+)_{1,2}", r"\1", text)
    text = re.sub(r"-\s+", "• ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _truncate(text: str, limit: int) -> str:
    """Truncate text to `limit` characters, breaking at the last word boundary."""
    if len(text) <= limit:
        return text
    truncated = text[:limit].rsplit(" ", 1)[0]
    return truncated + "…"


def _format_context(snippets: List[str]) -> str:
    """Format multiple snippets into a numbered context block."""
    parts = []
    for i, s in enumerate(snippets, 1):
        parts.append(f"[Snippet {i}]\n{s}")
    return "\n\n".join(parts)


def _area_intro(product_area: str) -> str:
    """Return a short context-setting sentence for the given product area."""
    intros = {
        "fraud_and_security":      "Regarding fraud prevention and security:",
        "dispute_resolution":      "Regarding dispute resolution:",
        "card_rules_and_fees":     "Regarding Visa card rules and fees:",
        "travel_support":          "Regarding travel-related card support:",
        "travellers_cheques":      "Regarding Visa Travellers Cheques:",
        "account_and_card":        "Regarding your Visa card:",
        "test_integrity":          "Regarding test integrity on HackerRank:",
        "assessment_scoring":      "Regarding assessment scoring:",
        "interview_management":    "Regarding HackerRank interviews:",
        "test_management":         "Regarding HackerRank test management:",
        "user_and_team_mgmt":      "Regarding user and team management on HackerRank:",
        "subscription_billing":    "Regarding your HackerRank subscription or billing:",
        "integrations":            "Regarding HackerRank integrations:",
        "certifications":          "Regarding HackerRank certifications:",
        "resume_and_career":       "Regarding HackerRank's career tools:",
        "platform_issues":         "Regarding platform issues:",
        "account_management":      "Regarding account management:",
        "hiring_process":          "Regarding HackerRank for hiring:",
        "security_and_compliance": "Regarding security and compliance for Claude:",
        "api_and_console":         "Regarding the Claude API and Console:",
        "billing_and_plans":       "Regarding Claude billing and plans:",
        "access_and_account":      "Regarding Claude account access:",
        "data_and_privacy":        "Regarding data and privacy with Claude:",
        "education_and_lti":       "Regarding Claude for Education:",
        "model_and_features":      "Regarding Claude's features:",
        "amazon_bedrock":          "Regarding Claude on Amazon Bedrock:",
        "general":                 "Regarding your inquiry:",
    }
    return intros.get(product_area, "Regarding your inquiry:")
