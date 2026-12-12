# Enterprise HR Policy Assistant (Responsible Corrective RAG)

An AI-powered HR policy assistant built with **Corrective RAG (CRAG)**, 6-checkpoint verification, security & PII guardrails, query caching, cost/latency telemetry, and a Human-in-the-Loop governance dashboard.

## Architecture & Checkpoints

```text
Employee Question
       |
       v
[1. Security & Safety Gate] -----> Prompt injection, policy abuse & PII redaction (0-100 Score)
       |
       v
[2. Query Cache Lookup] ---------> Instant response & $0 cost on verified repeated queries
       | (Cache Miss)
       v
[3. Internal Policy Retrieval] --> Paragraph-chunked ChromaDB search + distance threshold
       |
       v
[4. Evidence Sufficiency Check] -> LLM-as-a-Judge (JSON)
       |
       +--- Sufficient -----------------------------+
       |                                            v
       +--- Insufficient -> [4b. Web Search] -> [5. Grounded Answer (temp=0.0 + citations)]
                                                    |
                                                    v
                                         [6. Hallucination & Safety Audit]
                                                    |
                                                    v
                              [Confidence Threshold Check -> Auto-Verify or Human Review Queue]
```

## Covered Responsible AI & Engineering Criteria
- **Accuracy & Fact Grounding:** Paragraph-aware RAG chunking, inline citations (`[Filename, Page X]` / `[Web: URL]`), and post-generation hallucination auditing.
- **Cost & Latency Optimization:** Token/cost tracking per request, savings vs baseline comparison, efficient model routing, context isolation, and query caching with JSON import/export.
- **Security & AI Safety:** Real-time Security Score (0-100), prompt-injection blocking, and automatic PII redaction before external API calls.
- **Confidence & Thresholds:** Transparent 0-100 confidence score with interactive UI sliders for confidence and vector-distance cutoffs.
- **Human-in-the-Loop Governance:** Automatic escalation of low-confidence or flagged responses to a dedicated Human Review Queue with Approve/Reject workflows.

## Setup & Run Locally

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and set your OpenRouter key:
   ```env
   OPENROUTER_API_KEY=sk-or-v1-your_key_here
   ```
3. Index HR policies and launch the console:
   ```bash
   python ingest.py
   python -m streamlit run app.py
   ```
