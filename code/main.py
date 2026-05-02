"""
main.py — Entry point for the Support Triage Agent CLI.

Usage
-----
    python code/main.py
    python code/main.py --tickets support_tickets/support_tickets.csv
    python code/main.py --tickets support_tickets/support_tickets.csv \\
                        --output  support_tickets/output.csv

All paths are relative to the repository root.

LLM Integration
---------------
The agent uses OpenRouter (Llama 3.2 3B Instruct) to improve response quality
and justification clarity for replied tickets.

Set your API key before running:
    export OPENROUTER_API_KEY="sk-or-..."

If the key is not set or the API is unreachable, the system falls back to
deterministic corpus-based responses — the pipeline never crashes due to LLM failure.
"""

import argparse
import os
import sys
import time

# ---------------------------------------------------------------------------
# Ensure the code/ directory is on sys.path so agent.* and utils.* resolve
# regardless of the working directory the user invokes from.
# ---------------------------------------------------------------------------
CODE_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(CODE_DIR)
sys.path.insert(0, CODE_DIR)

# Default file paths (relative to repo root)
DEFAULT_INPUT  = os.path.join(REPO_ROOT, "support_tickets", "support_tickets.csv")
DEFAULT_OUTPUT = os.path.join(REPO_ROOT, "support_tickets", "output.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Support Triage Agent — processes tickets and writes structured output.\n"
            "Set OPENROUTER_API_KEY in your environment to enable LLM response polishing."
        )
    )
    parser.add_argument(
        "--tickets",
        default=DEFAULT_INPUT,
        help=f"Path to input CSV (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Path for output CSV (default: {DEFAULT_OUTPUT})",
    )
    return parser.parse_args()


def print_banner(llm_enabled: bool) -> None:
    llm_status = "OpenRouter LLM  ✓ enabled" if llm_enabled else "LLM  ✗ disabled (fallback mode)"
    print("\n" + "=" * 65)
    print("  Support Triage Agent")
    print(f"  Corpus-grounded  |  {llm_status}")
    print("=" * 65 + "\n")


def print_summary(results: list) -> None:
    replied    = sum(1 for r in results if r["status"] == "replied")
    escalated  = sum(1 for r in results if r["status"] == "escalated")
    llm_used   = sum(1 for r in results if r.get("llm_used", False))

    print("\n" + "=" * 65)
    print(f"  Tickets processed : {len(results)}")
    print(f"  Replied           : {replied}")
    print(f"  Escalated         : {escalated}")
    print(f"  LLM used          : {llm_used} / {replied} replied tickets")
    print("=" * 65)

    print(f"\n{'ID':<6} {'Status':<12} {'Area':<28} {'Type':<18} {'LLM':<5}")
    print("-" * 71)
    for r in results:
        llm_marker = "yes" if r.get("llm_used") else "no"
        print(
            f"{r['ticket_id']:<6} "
            f"{r['status']:<12} "
            f"{r['product_area']:<28} "
            f"{r['request_type']:<18} "
            f"{llm_marker:<5}"
        )
    print()


def main() -> None:
    args = parse_args()

    # Check LLM availability upfront (informational only — no hard dependency)
    llm_enabled = bool(os.getenv("OPENROUTER_API_KEY"))
    print_banner(llm_enabled)

    if not llm_enabled:
        print(
            "  NOTE: OPENROUTER_API_KEY is not set.\n"
            "  Responses will use plain corpus text (no LLM polishing).\n"
            "  To enable LLM: export OPENROUTER_API_KEY='sk-or-...'\n"
        )

    from utils.csv_handler import load_tickets, save_output
    from agent.pipeline    import run_pipeline
    from utils.logger      import get_logger

    logger = get_logger("triage")

    if not os.path.isfile(args.tickets):
        print(f"ERROR: Input file not found: {args.tickets}")
        sys.exit(1)

    print(f"Loading tickets from : {args.tickets}")
    tickets = load_tickets(args.tickets)
    print(f"Tickets loaded       : {len(tickets)}\n")

    start   = time.time()
    results = run_pipeline(tickets)
    elapsed = time.time() - start

    save_output(args.output, results)
    print(f"\nOutput written to    : {args.output}")
    print(f"Processing time      : {elapsed:.2f}s")

    print_summary(results)
    logger.info("Run complete — %d tickets in %.2fs", len(results), elapsed)


if __name__ == "__main__":
    main()
