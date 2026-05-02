"""
pipeline.py — Orchestrates the full triage pipeline for each ticket.

Steps:
  1. Normalise text
  2. Classify  → product, product_area, request_type, confidence
  3. Risk eval → status (replied | escalated), escalation_reason
  4. Retrieve  → top 2 corpus snippets from product-specific folder
  5. Generate  → customer-facing response (LLM-polished if status == "replied")
  6. Justify   → LLM-rewritten structured triage reasoning
  7. Log       → include whether LLM was used per ticket
  8. Return    → structured result dict

LLM usage rules:
  - LLM is called ONLY when status == "replied"
  - LLM rewrites/summarises retrieved content — it adds no new facts
  - On LLM failure, both generator and justification fall back gracefully
  - Escalated tickets never touch the LLM
"""

import re
from typing import Dict, List

from agent.classifier    import classify
from agent.risk_engine   import evaluate_risk
from agent.retriever     import retrieve
from agent.generator     import generate_response
from agent.justification import build_justification
from utils.logger        import get_logger, log_ticket_reasoning

logger = get_logger("triage")


# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    """
    Light text normalisation:
      - strip leading/trailing whitespace
      - collapse internal whitespace runs
      - remove null bytes
    """
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Single-ticket processing
# ---------------------------------------------------------------------------

def process_ticket(ticket: Dict) -> Dict:
    """
    Run the full pipeline for a single ticket.

    Parameters
    ----------
    ticket : dict with keys ticket_id, issue_text, subject, company

    Returns
    -------
    dict with keys:
        ticket_id, status, product_area, response, justification,
        request_type, llm_used
    """
    ticket_id  = ticket["ticket_id"]
    issue_text = _normalise(ticket.get("issue_text", ""))
    subject    = _normalise(ticket.get("subject", ""))
    company    = _normalise(ticket.get("company", ""))

    # Normalised ticket for downstream modules
    norm_ticket = {
        "ticket_id":  ticket_id,
        "issue_text": issue_text,
        "subject":    subject,
        "company":    company,
    }

    logger.info("Processing %s: '%s'", ticket_id, subject or issue_text[:60])

    # Step 2 — Classify
    classification = classify(norm_ticket)

    # Step 3 — Risk evaluation
    risk = evaluate_risk(norm_ticket, classification)

    # Step 4 — Retrieval (only for "replied"; skip I/O for escalated)
    product  = classification["product"]
    status   = risk["status"]
    snippets: List[str] = []

    if status == "replied":
        # Retrieve and cap to top 2 snippets (enforced in generator too)
        snippets = retrieve(product, issue_text)[:2]

        # If retrieval finds nothing useful, escalate rather than hallucinate
        if not snippets:
            risk["status"] = "escalated"
            risk["escalation_reason"] = (
                "No relevant corpus content found to ground a response. "
                "Human review recommended."
            )
            status = "escalated"

    # Step 5 — Generate response
    # llm_flag is a mutable container so generate_response can signal LLM usage
    llm_flag: List[bool] = []

    response = generate_response(
        status=status,
        snippets=snippets,
        product_area=classification["product_area"],
        issue_text=issue_text,
        llm_used_flag=llm_flag,
    )

    # Determine whether LLM was actually used
    llm_used = bool(llm_flag)

    # Step 6 — Justification (LLM-rewritten when status == "replied")
    justification = build_justification(norm_ticket, classification, risk)

    # Step 7 — Log reasoning including LLM usage
    log_ticket_reasoning(
        logger=logger,
        ticket_id=ticket_id,
        product=product,
        product_area=classification["product_area"],
        request_type=classification["request_type"],
        status=status,
        confidence=classification["confidence"],
        snippets=snippets,
    )
    logger.info("Ticket %s — LLM used: %s", ticket_id, llm_used)

    return {
        "ticket_id":     ticket_id,
        "status":        status,
        "product_area":  classification["product_area"],
        "response":      response,
        "justification": justification,
        "request_type":  classification["request_type"],
        "llm_used":      llm_used,
    }


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def run_pipeline(tickets: List[Dict]) -> List[Dict]:
    """Process all tickets and return a list of result dicts."""
    results = []
    for ticket in tickets:
        try:
            result = process_ticket(ticket)
        except Exception as exc:
            # Fail-safe: log and escalate rather than crash the whole run
            logger.error("Unexpected error on %s: %s", ticket.get("ticket_id"), exc)
            result = {
                "ticket_id":     ticket.get("ticket_id", "???"),
                "status":        "escalated",
                "product_area":  "unknown",
                "response": (
                    "This issue involves sensitive information or requires "
                    "account-specific investigation. It has been escalated to "
                    "our support team for further assistance."
                ),
                "justification": f"Pipeline error during processing: {exc}",
                "request_type":  "product_issue",
                "llm_used":      False,
            }
        results.append(result)
    return results
