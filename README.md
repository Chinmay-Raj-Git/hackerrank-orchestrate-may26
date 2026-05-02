# Support Triage Agent (HackerRank Orchestrate)

## Overview

This project implements a **terminal-based support triage agent** that processes support tickets across three ecosystems:

* HackerRank
* Claude
* Visa

The system classifies each ticket, determines whether it can be safely answered, retrieves relevant documentation from a local corpus, and generates a grounded response.

The solution strictly follows the hackathon constraints:

* Uses **only local corpus data**
* Avoids hallucination
* Escalates sensitive or unclear cases
* Produces deterministic outputs

---

## Architecture

The system is built as a **modular pipeline**:

```
Ticket → Classification → Risk Evaluation → Retrieval → Response → Justification → Output
```

### Key Components

#### 1. `main.py`

* CLI entry point
* Loads input CSV
* Runs pipeline
* Writes output CSV
* Displays summary

---

#### 2. `agent/pipeline.py`

* Orchestrates full processing for each ticket
* Handles:

  * classification
  * risk evaluation
  * retrieval
  * response generation
  * justification generation
* Includes fail-safe escalation on errors

---

#### 3. `agent/classifier.py`

* Identifies:

  * product (HackerRank / Claude / Visa)
  * product_area (domain category)
  * request_type (`product_issue`, `bug`, `feature_request`, `invalid`)
* Uses keyword-based rules with confidence scoring

---

#### 4. `agent/risk_engine.py`

* Determines whether to:

  * `replied`
  * `escalated`
* Escalates:

  * fraud / unauthorized transactions
  * account compromise
  * billing disputes
  * unclear or insufficient queries

---

#### 5. `agent/retriever.py`

* Searches local corpus (`data/`)
* Scoped to detected product folder
* Returns top relevant snippets
* Designed to be easily replaceable with vector search

---

#### 6. `agent/generator.py`

* Generates user-facing responses

Behavior:

* If `replied`:

  * Uses retrieved snippets
  * Optionally passes through LLM for clarity
* If `escalated`:

  * Returns fixed safe escalation message

---

#### 7. `agent/justification.py`

* Generates reasoning for:

  * classification
  * request type
  * escalation decision
* Uses structured format
* Optionally refined using LLM

---

#### 8. `agent/llm_client.py` (Optional Enhancement)

* Integrates OpenRouter API (Llama 3.2 3B Instruct)
* Used only for:

  * summarizing retrieved content
  * improving response clarity
  * formatting justification
* Never used as a source of facts

---

#### 9. `utils/csv_handler.py`

* Reads input tickets
* Writes output CSV with required schema

---

#### 10. `utils/logger.py`

* Logs reasoning for each ticket
* Helps debugging and evaluation

---

## Output Schema

The system generates `output.csv` with the following columns:

* `ticket_id`
* `status` (`replied` / `escalated`)
* `product_area`
* `response`
* `justification`
* `request_type`

---

## Key Design Decisions

### 1. Conservative Escalation

Sensitive issues (fraud, billing, account access) are escalated instead of answered to ensure safety.

---

### 2. Corpus-Only Grounding

All responses are strictly derived from local documentation.
No external knowledge is used.

---

### 3. LLM as a Language Layer (Optional)

The LLM is used only to:

* rewrite responses clearly
* structure justification

It does **not introduce new information**.

---

### 4. Deterministic Behavior

* Low-temperature LLM usage
* Rule-based classification and risk logic
* Consistent outputs across runs

---

### 5. Modular Design

Each component is isolated and replaceable:

* retriever → can upgrade to FAISS/vector DB
* classifier → can upgrade to ML/LLM
* generator → can be enhanced independently

---

## How to Run

```bash
python code/main.py
```

(Optional) Set API key for LLM:

```bash
export OPENROUTER_API_KEY=your_key_here
```

If no API key is provided:

* system falls back to rule-based responses

---

## Improvements Implemented

* Structured classification and decision pipeline
* Scoped retrieval for better accuracy
* Clear and actionable response formatting
* Strong justification generation
* Optional LLM integration for language refinement
* Robust fallback mechanisms

---

## Limitations

* Keyword-based classification may miss edge cases
* Retrieval is simple (no embeddings yet)
* LLM usage depends on API availability

---

## Future Improvements

* Vector-based retrieval (FAISS)
* Better semantic classification
* Confidence-based routing improvements
* Multi-step reasoning for complex tickets

---

## Summary

This solution balances:

* **accuracy (rule-based + retrieval)**
* **safety (strict escalation rules)**
* **clarity (LLM-assisted generation)**

while remaining fully compliant with hackathon constraints.
