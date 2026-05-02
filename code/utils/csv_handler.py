"""
csv_handler.py — Load input tickets and write structured output.

Input CSV columns : Issue, Subject, Company   (raw from repo)
Output CSV columns: ticket_id, status, product_area, response,
                    justification, request_type, llm_used       (strict schema)
"""

import csv
import os
from typing import List, Dict


def load_tickets(filepath: str) -> List[Dict]:
    """
    Read support_tickets.csv.
    Returns a list of dicts with normalised keys:
        ticket_id, issue_text, subject, company
    """
    tickets = []
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            issue   = (row.get("Issue")   or row.get("issue")   or "").strip()
            subject = (row.get("Subject") or row.get("subject") or "").strip()
            company = (row.get("Company") or row.get("company") or "").strip()

            tickets.append({
                "ticket_id":  f"T{idx:03d}",
                "issue_text": issue,
                "subject":    subject,
                "company":    company,
            })
    return tickets


def save_output(filepath: str, results: List[Dict]) -> None:
    """
    Write triage results to output CSV with the extended schema:
        ticket_id, status, product_area, response, justification,
        request_type, llm_used
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    fieldnames = [
        "ticket_id",
        "status",
        "product_area",
        "response",
        "justification",
        "request_type",
        "llm_used",
    ]

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
