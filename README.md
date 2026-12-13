# Enterprise HR Policy Assistant (LangGraph + LangSmith Edition)

An Agentic Corrective RAG HR Policy Assistant built with **LangGraph** (stateful conditional workflow orchestration), **LangSmith** (end-to-end LLM & retriever tracing), **Hybrid Retrieval (ChromaDB Vectors + BM25 via RRF)**, **PBKDF2 Authentication & RBAC**, **Security/PII Guardrails**, **Query Caching**, and a **Human-in-the-Loop Governance Dashboard**.

## LangGraph Architecture

```text
START
  └─► security_gate (Checkpoint 1: Injection Block + PII Redaction)
        ├─[blocked]─► finalize_and_log ─► END
        └─[safe]────► cache_lookup (Checkpoint 2: cache.json)
                        ├─[hit]──► finalize_and_log ─► END
                        └─[miss]─► hybrid_retrieve (Checkpoint 3: BM25 + ChromaDB RRF)
                                     └─► sufficiency_router (Checkpoint 4: Scope Grader)
                                           ├─[sufficient]─► skip_web ────► generate_answer ─► hallucination_audit ─► finalize_and_log ─► END
                                           ├─[web_needed]─► web_fallback ─► generate_answer ─► hallucination_audit ─► finalize_and_log ─► END
                                           └─[abstain]────► skip_web ────► abstain_no_evidence ────────────────────► finalize_and_log ─► END
```

## Quick Setup

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows (or: source venv/bin/activate on Linux/Mac)
   pip install -r requirements.txt
   ```

2. Create `.env` from `.env.example` and add your keys:
   ```env
   OPENROUTER_API_KEY=sk-or-v1-your_openrouter_key_here
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=lsv2_pt_your_langsmith_key_here
   LANGSMITH_PROJECT=hr-copilot-langgraph
   LANGSMITH_ENDPOINT=https://api.smith.langchain.com
   ```
   *(Get a free LangSmith API key at https://smith.langchain.com/ -> Settings -> API Keys. The app still runs cleanly in Local Trace mode if `LANGSMITH_API_KEY` is omitted.)*

3. Index policies and run the app:
   ```bash
   python ingest.py
   python -m streamlit run app.py
   ```

## Demo Accounts
- **HR Admin (`HR_ADMIN`):** `admin` / `admin123` (Full access: Chat, Governance Dashboard, Human Review Queue, Policy Upload, Thresholds)
- **Employee (`EMPLOYEE`):** `employee` / `emp123` (Chat, Traces, Evidence, Flag for Review)
