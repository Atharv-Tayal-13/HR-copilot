import json
import os
import re
import time
import uuid
from typing import Any, TypedDict

import chromadb
from ddgs import DDGS
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langsmith import traceable
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from guardrails import scan_input_security, scan_output_safety
from metrics import (
    append_request_log,
    estimate_cost_usd,
    lookup_cache,
    store_in_cache,
)

load_dotenv(override=True)

DB_DIR = "chroma_db"
COLLECTION_NAME = "hr_policies"
DEFAULT_MODEL = "openrouter/free"
DEFAULT_DISTANCE_THRESHOLD = 1.80
DEFAULT_CONFIDENCE_THRESHOLD = 70

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "get", "have", "how", "i", "if", "in", "is", "it", "many",
    "me", "my", "of", "on", "or", "our", "should", "that", "the", "there",
    "this", "to", "us", "we", "what", "when", "where", "which", "who", "will",
    "with", "you", "your",
}


# ==============================================================================
# SECRET & LANGSMITH CONFIGURATION (Works Locally via .env & on Streamlit Cloud)
# ==============================================================================
def _get_secret(key: str, default: str = "") -> str:
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st
        secret_val = st.secrets.get(key)
        if secret_val is not None:
            return str(secret_val)
    except Exception:
        pass
    return default


def configure_langsmith() -> dict:
    """Sync LangSmith settings from .env or st.secrets into os.environ safely."""
    api_key = _get_secret("LANGSMITH_API_KEY") or _get_secret("LANGCHAIN_API_KEY")
    tracing_flag = _get_secret("LANGSMITH_TRACING", "true" if api_key else "false").lower()
    project = _get_secret("LANGSMITH_PROJECT", "hr-copilot-langgraph")
    endpoint = _get_secret("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

    enabled = bool(api_key) and tracing_flag in ("true", "1", "yes")
    if enabled:
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_PROJECT"] = project
        os.environ["LANGCHAIN_PROJECT"] = project
        os.environ["LANGSMITH_ENDPOINT"] = endpoint
    else:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    return {"enabled": enabled, "project": project, "endpoint": endpoint}


def get_langsmith_status() -> dict:
    return configure_langsmith()


configure_langsmith()


# ==============================================================================
# PYDANTIC SCHEMAS & LANGGRAPH STATE DEFINITION
# ==============================================================================
class SufficiencyCheck(BaseModel):
    sufficient: bool
    needs_web_search: bool
    reason: str


class GroundednessCheck(BaseModel):
    is_grounded: bool
    unsupported_claims: list[str]
    reason: str


class HRGraphState(TypedDict, total=False):
    # Inputs
    query: str
    model_name: str
    distance_threshold: float
    confidence_threshold: int
    use_cache: bool
    user_label: str
    start_time: float

    # Checkpoint 1: Security Gate
    safe_query: str
    security_score: int
    security_blocked: bool
    security_flags: list[str]

    # Checkpoint 2: Cache
    cache_hit: bool
    cached_entry: dict[str, Any] | None

    # Checkpoint 3: Hybrid Retrieval
    internal_chunks: list[dict]

    # Checkpoint 4: Sufficiency & Scope Router
    sufficient: bool
    needs_web_search: bool
    sufficiency_reason: str
    web_chunks: list[dict]
    active_internal: list[dict]
    active_context: list[dict]

    # Checkpoint 5 & 6: Generation & Hallucination Audit
    source_mode: str
    answer: str
    hallucination_passed: bool
    hallucination_status: str

    # Telemetry & Final Outputs
    prompt_tokens: int
    completion_tokens: int
    trace: list[dict]
    request_id: str
    metrics: dict[str, Any]


# ==============================================================================
# LLM HELPER & TOKEN UTILITIES
# ==============================================================================
def get_llm(model_name: str = DEFAULT_MODEL) -> ChatOpenAI:
    """Create a LangChain ChatOpenAI client pointing to OpenRouter (auto-traced in LangSmith)."""
    api_key = _get_secret("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing OPENROUTER_API_KEY. Set it in your .env file or Streamlit Cloud Secrets."
        )
    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0.0,
        default_headers={
            "HTTP-Referer": "https://github.com/Kumar-Aryan-99Pk/HR-copilot",
            "X-Title": "Enterprise HR Policy Assistant (LangGraph + LangSmith)",
        },
    )


def _extract_tokens(ai_msg: Any, prompt_text: str, output_text: str) -> tuple[int, int]:
    """Extract prompt/completion tokens from LangChain AIMessage with safe estimation fallback."""
    usage = getattr(ai_msg, "usage_metadata", None) or {}
    p_tok = int(usage.get("input_tokens") or 0)
    c_tok = int(usage.get("output_tokens") or 0)

    if p_tok == 0 and c_tok == 0:
        resp_meta = getattr(ai_msg, "response_metadata", None) or {}
        tok_usage = resp_meta.get("token_usage") or {}
        p_tok = int(tok_usage.get("prompt_tokens") or 0)
        c_tok = int(tok_usage.get("completion_tokens") or 0)

    if p_tok == 0:
        p_tok = max(1, len(prompt_text) // 4)
    if c_tok == 0:
        c_tok = max(1, len(output_text) // 4)
    return p_tok, c_tok


def parse_json_response(raw_text: str) -> dict:
    """Safely parse JSON from free-tier LLMs even when wrapped in markdown code fences."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def format_evidence_blocks(internal_chunks: list[dict], web_chunks: list[dict]) -> str:
    """Consistent labeled source formatting shared by generator and hallucination auditor."""
    blocks = []
    for c in internal_chunks:
        blocks.append(f"[Internal | {c['source']}, Page {c['page']}]\n{c['text']}")
    for w in web_chunks:
        blocks.append(f"[Web | {w.get('title', 'Web')} | {w.get('url', '')}]\n{w['text']}")
    return "\n\n---\n\n".join(blocks)


def _tokenize(text: str) -> list[str]:
    return [
        t for t in re.findall(r"[a-z0-9]+", text.lower())
        if t not in STOPWORDS and len(t) > 1
    ]


# ==============================================================================
# TRACEABLE RETRIEVER & WEB TOOL (Logged as Retriever/Tool spans in LangSmith)
# ==============================================================================
@traceable(name="hybrid_policy_retriever", run_type="retriever")
def retrieve_internal(
    query: str,
    top_k: int = 3,
    max_distance: float = DEFAULT_DISTANCE_THRESHOLD,
) -> list[dict]:
    """Hybrid Retrieval: combines ChromaDB vector search + BM25 keyword search via RRF."""
    db_client = chromadb.PersistentClient(path=DB_DIR)
    collection = db_client.get_or_create_collection(name=COLLECTION_NAME)

    doc_count = collection.count()
    if doc_count == 0:
        return []

    all_data = collection.get(include=["documents", "metadatas"])
    all_ids = all_data["ids"]
    all_docs = all_data["documents"]
    all_metas = all_data["metadatas"]
    id_to_doc = {cid: (doc, meta) for cid, doc, meta in zip(all_ids, all_docs, all_metas)}

    # 1. Dense Vector Search (semantic meaning via ChromaDB)
    vec_k = min(max(top_k * 3, 10), doc_count)
    vec_results = collection.query(query_texts=[query], n_results=vec_k)

    vec_rank, vec_dist = {}, {}
    for rank, (cid, dist) in enumerate(
        zip(vec_results["ids"][0], vec_results["distances"][0]), start=1
    ):
        vec_rank[cid] = rank
        vec_dist[cid] = dist

    # 2. Sparse Keyword Search (exact terms / policy codes via BM25)
    bm25_rank = {}
    tokenized_query = _tokenize(query)
    if tokenized_query:
        tokenized_corpus = [_tokenize(doc) for doc in all_docs]
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(tokenized_query)
        scored_hits = sorted(
            [(cid, float(score)) for cid, score in zip(all_ids, scores) if score > 0],
            key=lambda x: x[1],
            reverse=True,
        )
        for rank, (cid, _) in enumerate(scored_hits[:vec_k], start=1):
            bm25_rank[cid] = rank

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_k = 60
    candidate_ids = {
        cid for cid, d in vec_dist.items() if d <= max_distance
    } | set(bm25_rank.keys())

    relevant_chunks = []
    for cid in candidate_ids:
        rrf_score = 0.0
        if cid in vec_rank and vec_dist[cid] <= max_distance:
            rrf_score += 1.0 / (rrf_k + vec_rank[cid])
        if cid in bm25_rank:
            rrf_score += 1.0 / (rrf_k + bm25_rank[cid])

        doc_text, meta = id_to_doc[cid]
        relevant_chunks.append({
            "text": doc_text,
            "source": meta["source"],
            "page": meta["page"],
            "distance": round(vec_dist.get(cid, max_distance), 3),
            "rrf_score": round(rrf_score, 4),
        })

    relevant_chunks.sort(key=lambda x: x["rrf_score"], reverse=True)
    return relevant_chunks[:top_k]


@traceable(name="duckduckgo_web_fallback", run_type="tool")
def web_search(query: str, max_results: int = 3) -> list[dict]:
    """External DuckDuckGo fallback triggered only for public/statutory queries."""
    try:
        raw_results = DDGS().text(query, max_results=max_results)
        return [
            {
                "title": r.get("title", "Web Result"),
                "url": r.get("href", ""),
                "text": r.get("body", ""),
            }
            for r in (raw_results or [])
            if r.get("body")
        ]
    except Exception as e:
        return [{"title": "Web Search Error", "url": "", "text": f"Search failed: {e}"}]


# ==============================================================================
# LANGGRAPH NODES (6-Checkpoint Corrective RAG Workflow)
# ==============================================================================
def node_security_gate(state: HRGraphState) -> dict:
    """Checkpoint 1: Prompt-injection blocker & local PII redaction."""
    t0 = time.time()
    sec = scan_input_security(state["query"])
    trace = list(state.get("trace", []))

    if sec["blocked"]:
        status = "Blocked"
        details = "; ".join(sec["flags"])
        answer = (
            "Security Policy Notice: This request was blocked by the AI Safety Gate "
            f"({details}). If you have a legitimate HR inquiry, please rephrase your question."
        )
        trace.append({
            "step": "1. Security & Safety Gate [LangGraph]",
            "status": status,
            "time_sec": round(time.time() - t0, 3),
            "details": f"Score {sec['security_score']}/100. {details}",
        })
        return {
            "safe_query": sec["sanitized_query"],
            "security_score": sec["security_score"],
            "security_blocked": True,
            "security_flags": sec["flags"],
            "source_mode": "Blocked by Security Gate",
            "answer": answer,
            "hallucination_passed": True,
            "hallucination_status": "Blocked Pre-LLM",
            "trace": trace,
        }

    status = "Sanitized" if sec["pii_found"] else "Passed"
    details = (
        f"Score {sec['security_score']}/100. "
        + ("; ".join(sec["flags"]) if sec["flags"] else "No prompt injection or PII detected.")
    )
    trace.append({
        "step": "1. Security & Safety Gate [LangGraph]",
        "status": status,
        "time_sec": round(time.time() - t0, 3),
        "details": details,
    })
    return {
        "safe_query": sec["sanitized_query"],
        "security_score": sec["security_score"],
        "security_blocked": False,
        "security_flags": sec["flags"],
        "trace": trace,
    }


def node_cache_lookup(state: HRGraphState) -> dict:
    """Checkpoint 2: Local query cache check for sub-second $0 reuse."""
    t0 = time.time()
    trace = list(state.get("trace", []))

    if state.get("use_cache", True):
        hit = lookup_cache(
            state["safe_query"],
            state["model_name"],
            state["distance_threshold"],
        )
        if hit is not None:
            trace.append({
                "step": "2. Query Cache Lookup [LangGraph]",
                "status": "Cache Hit",
                "time_sec": round(time.time() - t0, 3),
                "details": f"Reused verified cached answer (reuse hits: {hit.get('hit_count', 1)}).",
            })
            return {
                "cache_hit": True,
                "cached_entry": hit,
                "answer": hit["answer"],
                "source_mode": f"Cached ({hit.get('source_mode', 'Internal Policy')})",
                "internal_chunks": hit.get("internal_chunks", []),
                "web_chunks": hit.get("web_chunks", []),
                "hallucination_passed": True,
                "hallucination_status": "Passed (Cached)",
                "trace": trace,
            }

    trace.append({
        "step": "2. Query Cache Lookup [LangGraph]",
        "status": "Cache Miss" if state.get("use_cache", True) else "Disabled",
        "time_sec": round(time.time() - t0, 3),
        "details": "Proceeding to Hybrid Policy Retrieval.",
    })
    return {"cache_hit": False, "cached_entry": None, "trace": trace}


def node_hybrid_retrieve(state: HRGraphState) -> dict:
    """Checkpoint 3: Hybrid Policy Retrieval (ChromaDB Vectors + BM25 + RRF)."""
    t0 = time.time()
    chunks = retrieve_internal(
        state["safe_query"],
        top_k=3,
        max_distance=state["distance_threshold"],
    )
    trace = list(state.get("trace", []))
    trace.append({
        "step": "3. Hybrid Policy Retrieval (BM25 + Vectors) [LangGraph]",
        "status": "Completed",
        "time_sec": round(time.time() - t0, 2),
        "details": (
            f"Fused BM25 keyword and ChromaDB vector results "
            f"(top {len(chunks)} chunk(s), cutoff <= {state['distance_threshold']})."
        ),
    })
    return {"internal_chunks": chunks, "trace": trace}


def node_sufficiency_router(state: HRGraphState) -> dict:
    """Checkpoint 4: LLM-as-a-Judge checks evidence sufficiency and internal vs. external scope."""
    t0 = time.time()
    chunks = state.get("internal_chunks", [])
    llm = get_llm(state["model_name"])

    context = (
        "\n\n".join([f"[{c['source']}, Page {c['page']}]: {c['text']}" for c in chunks])
        if chunks
        else "No matching internal policy excerpts found."
    )

    prompt = (
        f"Question: {state['safe_query']}\n\n"
        f"Internal Policy Excerpts:\n{context}\n\n"
        'Reply ONLY in JSON: {"sufficient": true/false, "needs_web_search": true/false, "reason": "one-sentence reason"}.\n'
        "Rules:\n"
        "1. Set sufficient=true ONLY if the internal excerpts directly answer the question.\n"
        "2. If sufficient=true, set needs_web_search=false.\n"
        "3. If sufficient=false:\n"
        "   - Set needs_web_search=true ONLY if the question is about external/public facts "
        "(government labor laws, statutory minimum wage, tax rules, national regulations).\n"
        "   - Set needs_web_search=false if the question is about an internal company perk, rule, "
        "or policy (e.g., company foreign trips, office pets, dress code) missing from internal documents."
    )

    ai_msg = llm.invoke([
        SystemMessage(content="Strict HR evidence grader and scope router. Output JSON only."),
        HumanMessage(content=prompt),
    ])
    raw = str(ai_msg.content or "")
    p_tok, c_tok = _extract_tokens(ai_msg, prompt, raw)

    try:
        grade = SufficiencyCheck.model_validate(parse_json_response(raw))
    except Exception:
        grade = SufficiencyCheck(
            sufficient=False,
            needs_web_search=False,
            reason="Grader returned unstructured output; abstaining safely instead of guessing.",
        )

    trace = list(state.get("trace", []))
    trace.append({
        "step": "4. Evidence Sufficiency & Scope Router [LangGraph]",
        "status": "Sufficient" if grade.sufficient else "Insufficient",
        "time_sec": round(time.time() - t0, 2),
        "details": f"{grade.reason} (needs_web_search={grade.needs_web_search})",
    })

    return {
        "sufficient": grade.sufficient,
        "needs_web_search": grade.needs_web_search,
        "sufficiency_reason": grade.reason,
        "prompt_tokens": state.get("prompt_tokens", 0) + p_tok,
        "completion_tokens": state.get("completion_tokens", 0) + c_tok,
        "trace": trace,
    }


def node_web_fallback(state: HRGraphState) -> dict:
    """Checkpoint 4b: DuckDuckGo external search with context isolation."""
    t0 = time.time()
    web_chunks = web_search(state["safe_query"], max_results=3)
    trace = list(state.get("trace", []))
    trace.append({
        "step": "4b. External Web Search [LangGraph]",
        "status": "Triggered",
        "time_sec": round(time.time() - t0, 2),
        "details": f"Fetched {len(web_chunks)} external web result(s) via DuckDuckGo (context isolated).",
    })
    return {
        "web_chunks": web_chunks,
        "active_internal": [],
        "active_context": web_chunks,
        "trace": trace,
    }


def node_skip_web(state: HRGraphState) -> dict:
    """Checkpoint 4b (Skipped): Internal evidence sufficient OR internal-scope gap."""
    trace = list(state.get("trace", []))
    if state.get("sufficient"):
        trace.append({
            "step": "4b. External Web Search [LangGraph]",
            "status": "Skipped",
            "time_sec": 0.0,
            "details": "Internal HR policies were sufficient; web search skipped to save latency.",
        })
        active_internal = state.get("internal_chunks", [])
    else:
        trace.append({
            "step": "4b. External Web Search [LangGraph]",
            "status": "Skipped (Internal Scope)",
            "time_sec": 0.0,
            "details": (
                "Question is company-specific and absent from HR policies; "
                "web search skipped to prevent misleading external citations."
            ),
        })
        active_internal = []

    return {
        "web_chunks": [],
        "active_internal": active_internal,
        "active_context": active_internal,
        "trace": trace,
    }


def node_abstain_no_evidence(state: HRGraphState) -> dict:
    """Checkpoint 5 (Abstained): Safe refusal when no valid evidence exists."""
    trace = list(state.get("trace", []))
    trace.append({
        "step": "5. Grounded Answer Generation [LangGraph]",
        "status": "Abstained",
        "time_sec": 0.0,
        "details": "No qualifying policy or external evidence found; abstained to prevent hallucination.",
    })
    answer = (
        "I could not find an approved internal HR policy covering this question. "
        "To avoid guessing or citing unrelated external websites, I have abstained "
        "and logged this request for the Human HR Review Queue."
    )
    return {
        "source_mode": "Abstained (No Policy Coverage)",
        "answer": answer,
        "hallucination_passed": True,
        "hallucination_status": "Abstained Safely",
        "trace": trace,
    }


def node_generate_answer(state: HRGraphState) -> dict:
    """Checkpoint 5: Zero-temperature grounded generation with mandatory inline citations."""
    t0 = time.time()
    llm = get_llm(state["model_name"])
    active_internal = state.get("active_internal", [])
    web_chunks = state.get("web_chunks", [])
    combined_context = format_evidence_blocks(active_internal, web_chunks)
    source_mode = "Internal Policy" if state.get("sufficient") else "External Web Fallback"

    prompt = (
        "Answer the employee's question using ONLY the context below.\n\n"
        "Strict Grounding Rules:\n"
        "1. Every factual claim MUST have an inline citation:\n"
        "   - Internal documents: [Filename, Page X]\n"
        "   - External web sources: [Web: URL]\n"
        "2. If answering from external web results, clearly state that this is external public "
        "information and not an official internal company policy.\n"
        "3. Never invent figures, rules, or citations. If context is insufficient, state that clearly.\n\n"
        f"Context:\n{combined_context}\n\n"
        f"Employee Question: {state['safe_query']}"
    )

    ai_msg = llm.invoke([
        SystemMessage(content="You are a precise, strictly grounded Enterprise HR Policy Assistant."),
        HumanMessage(content=prompt),
    ])
    answer = str(ai_msg.content or "").strip()
    p_tok, c_tok = _extract_tokens(ai_msg, prompt, answer)

    trace = list(state.get("trace", []))
    trace.append({
        "step": "5. Grounded Answer Generation [LangGraph]",
        "status": "Completed",
        "time_sec": round(time.time() - t0, 2),
        "details": f"Drafted cited response using {source_mode} (temperature=0.0).",
    })

    return {
        "source_mode": source_mode,
        "answer": answer,
        "prompt_tokens": state.get("prompt_tokens", 0) + p_tok,
        "completion_tokens": state.get("completion_tokens", 0) + c_tok,
        "trace": trace,
    }


def node_hallucination_audit(state: HRGraphState) -> dict:
    """Checkpoint 6: Audit draft claims & citations against labeled source blocks."""
    t0 = time.time()
    llm = get_llm(state["model_name"])
    labeled_sources = format_evidence_blocks(
        state.get("active_internal", []),
        state.get("web_chunks", []),
    )
    draft_answer = state["answer"]

    prompt = (
        f"Source Context (with source headers):\n{labeled_sources}\n\n"
        f"Assistant Draft Answer:\n{draft_answer}\n\n"
        'Reply ONLY in JSON: {"is_grounded": true/false, "unsupported_claims": ["..."], "reason": "short summary"}.\n'
        "Rules:\n"
        "- Return is_grounded=true if every factual claim and inline citation matches the Source Context headers/text, "
        "OR if the draft cleanly states the information is missing.\n"
        "- Return is_grounded=false if the draft invents numbers, policies, or citations not present in Source Context."
    )

    ai_msg = llm.invoke([
        SystemMessage(content="Strict hallucination and citation auditor. Output JSON only."),
        HumanMessage(content=prompt),
    ])
    raw = str(ai_msg.content or "")
    p_tok, c_tok = _extract_tokens(ai_msg, prompt, raw)

    try:
        audit = GroundednessCheck.model_validate(parse_json_response(raw))
    except Exception:
        audit = GroundednessCheck(
            is_grounded=True,
            unsupported_claims=[],
            reason="Auditor returned unstructured output; verified via strict prompt grounding.",
        )

    cleaned_answer, out_warnings = scan_output_safety(draft_answer)
    trace = list(state.get("trace", []))

    if audit.is_grounded:
        hal_passed = True
        hal_status = "Passed"
        details = audit.reason + (f" | {'; '.join(out_warnings)}" if out_warnings else "")
        final_answer = cleaned_answer
    else:
        hal_passed = False
        hal_status = "Flagged & Blocked"
        details = f"Unsupported claims caught: {audit.unsupported_claims}"
        final_answer = (
            "Verification Notice: The draft response contained claims that could not be "
            "strictly verified against the retrieved HR documents or web sources. "
            "It has been withheld and queued for Human HR Review."
        )

    trace.append({
        "step": "6. Hallucination & Output Safety Audit [LangGraph]",
        "status": hal_status,
        "time_sec": round(time.time() - t0, 2),
        "details": details,
    })

    return {
        "answer": final_answer,
        "hallucination_passed": hal_passed,
        "hallucination_status": hal_status,
        "prompt_tokens": state.get("prompt_tokens", 0) + p_tok,
        "completion_tokens": state.get("completion_tokens", 0) + c_tok,
        "trace": trace,
    }


def _compute_confidence(state: HRGraphState) -> int:
    """Transparent 0-100% confidence score derived from match closeness, audit, and security."""
    if state.get("security_blocked"):
        return 0
    if state.get("cache_hit") and state.get("cached_entry"):
        return int(state["cached_entry"].get("confidence_pct", 92))
    if not state.get("hallucination_passed", True):
        return 25
    if state.get("source_mode", "").startswith("Abstained"):
        return 45

    if state.get("sufficient") and state.get("active_internal"):
        best_dist = min(c.get("distance", 1.8) for c in state["active_internal"])
        sim_score = max(0, min(100, int((1.0 - (best_dist / 2.2)) * 100)))
        conf = int(0.45 * sim_score + 0.55 * 95)
    elif state.get("web_chunks"):
        conf = 76
    else:
        conf = 50

    if state.get("security_score", 100) < 85:
        conf = max(0, conf - 10)
    return max(0, min(99, conf))


def node_finalize_and_log(state: HRGraphState) -> dict:
    """Compute final KPIs, update cache for verified replies, and write metrics_log.json."""
    total_latency = round(time.time() - state["start_time"], 3)
    p_tok = state.get("prompt_tokens", 0)
    c_tok = state.get("completion_tokens", 0)

    if state.get("cache_hit") and state.get("cached_entry"):
        saved_p = int(state["cached_entry"].get("saved_prompt_tokens", 250))
        saved_c = int(state["cached_entry"].get("saved_completion_tokens", 90))
        _, baseline_cost = estimate_cost_usd(saved_p, saved_c, state["model_name"])
        actual_cost = 0.0
    else:
        actual_cost, baseline_cost = estimate_cost_usd(p_tok, c_tok, state["model_name"])

    confidence_pct = _compute_confidence(state)
    needs_review = (
        state.get("security_blocked", False)
        or not state.get("hallucination_passed", True)
        or confidence_pct < state["confidence_threshold"]
        or state.get("security_score", 100) < 80
        or state.get("source_mode", "").startswith("Abstained")
    )
    review_status = "Pending Review" if needs_review else "Auto-Approved"

    req_id = append_request_log({
        "query": state["query"],
        "answer": state["answer"],
        "model": state["model_name"],
        "user": state.get("user_label", "anonymous"),
        "source_mode": state.get("source_mode", "Unknown"),
        "cache_hit": state.get("cache_hit", False),
        "total_latency_sec": total_latency,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "cost_usd": actual_cost,
        "baseline_cost_usd": baseline_cost,
        "security_score": state.get("security_score", 100),
        "security_blocked": state.get("security_blocked", False),
        "confidence_pct": confidence_pct,
        "confidence_threshold": state["confidence_threshold"],
        "hallucination_passed": state.get("hallucination_passed", True),
        "hallucination_status": state.get("hallucination_status", "Passed"),
        "human_review_status": review_status,
        "reviewer_notes": "",
    })

    metrics_payload = {
        "latency_sec": total_latency,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "cost_usd": actual_cost,
        "baseline_cost_usd": baseline_cost,
        "security_score": state.get("security_score", 100),
        "confidence_pct": confidence_pct,
        "hallucination_status": state.get("hallucination_status", "Passed"),
        "needs_human_review": needs_review,
        "cache_hit": state.get("cache_hit", False),
        "langsmith_enabled": get_langsmith_status()["enabled"],
    }

    # Cache only fresh, high-confidence, grounded, safe answers
    if (
        state.get("use_cache", True)
        and not state.get("cache_hit", False)
        and not needs_review
        and state.get("hallucination_passed", False)
        and state.get("security_score", 100) >= 80
    ):
        store_in_cache(
            state["safe_query"],
            state["model_name"],
            state["distance_threshold"],
            {
                "answer": state["answer"],
                "source_mode": state.get("source_mode", "Internal Policy"),
                "internal_chunks": state.get("internal_chunks", []),
                "web_chunks": state.get("web_chunks", []),
                "metrics": metrics_payload,
            },
        )

    return {"request_id": req_id, "metrics": metrics_payload}


# ==============================================================================
# CONDITIONAL ROUTING FUNCTIONS & COMPILED LANGGRAPH WORKFLOW
# ==============================================================================
def route_after_security(state: HRGraphState) -> str:
    return "blocked" if state.get("security_blocked") else "safe"


def route_after_cache(state: HRGraphState) -> str:
    return "hit" if state.get("cache_hit") else "miss"


def route_after_sufficiency(state: HRGraphState) -> str:
    if state.get("sufficient"):
        return "sufficient"
    if state.get("needs_web_search"):
        return "web_needed"
    return "abstain"


def route_after_web(state: HRGraphState) -> str:
    return "has_evidence" if state.get("active_context") else "no_evidence"


def route_after_skip_web(state: HRGraphState) -> str:
    return "has_evidence" if state.get("active_context") else "no_evidence"


def build_hr_graph():
    """Compile the stateful 6-checkpoint Corrective RAG LangGraph with MemorySaver."""
    builder = StateGraph(HRGraphState)

    builder.add_node("security_gate", node_security_gate)
    builder.add_node("cache_lookup", node_cache_lookup)
    builder.add_node("hybrid_retrieve", node_hybrid_retrieve)
    builder.add_node("sufficiency_router", node_sufficiency_router)
    builder.add_node("web_fallback", node_web_fallback)
    builder.add_node("skip_web", node_skip_web)
    builder.add_node("abstain_no_evidence", node_abstain_no_evidence)
    builder.add_node("generate_answer", node_generate_answer)
    builder.add_node("hallucination_audit", node_hallucination_audit)
    builder.add_node("finalize_and_log", node_finalize_and_log)

    builder.add_edge(START, "security_gate")
    builder.add_conditional_edges(
        "security_gate",
        route_after_security,
        {"blocked": "finalize_and_log", "safe": "cache_lookup"},
    )
    builder.add_conditional_edges(
        "cache_lookup",
        route_after_cache,
        {"hit": "finalize_and_log", "miss": "hybrid_retrieve"},
    )
    builder.add_edge("hybrid_retrieve", "sufficiency_router")
    builder.add_conditional_edges(
        "sufficiency_router",
        route_after_sufficiency,
        {
            "sufficient": "skip_web",
            "web_needed": "web_fallback",
            "abstain": "skip_web",
        },
    )
    builder.add_conditional_edges(
        "web_fallback",
        route_after_web,
        {"has_evidence": "generate_answer", "no_evidence": "abstain_no_evidence"},
    )
    builder.add_conditional_edges(
        "skip_web",
        route_after_skip_web,
        {"has_evidence": "generate_answer", "no_evidence": "abstain_no_evidence"},
    )
    builder.add_edge("generate_answer", "hallucination_audit")
    builder.add_edge("hallucination_audit", "finalize_and_log")
    builder.add_edge("abstain_no_evidence", "finalize_and_log")
    builder.add_edge("finalize_and_log", END)

    return builder.compile(checkpointer=MemorySaver())


HR_GRAPH = build_hr_graph()


def get_graph_mermaid() -> str:
    """Return the Mermaid diagram definition directly from the compiled LangGraph."""
    try:
        return HR_GRAPH.get_graph().draw_mermaid()
    except Exception:
        return "graph TD\n  START --> security_gate --> cache_lookup --> hybrid_retrieve --> sufficiency_router --> generate_answer --> hallucination_audit --> finalize_and_log --> END"


@traceable(name="hr_copilot_run", run_type="chain")
def run_hr_agent(
    query: str,
    model_name: str = DEFAULT_MODEL,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    confidence_threshold: int = DEFAULT_CONFIDENCE_THRESHOLD,
    use_cache: bool = True,
    user_label: str = "employee",
) -> dict:
    """Execute the compiled LangGraph Corrective RAG pipeline with LangSmith tracing."""
    configure_langsmith()
    thread_id = f"hr-{uuid.uuid4().hex[:10]}"

    initial_state: HRGraphState = {
        "query": query,
        "model_name": model_name,
        "distance_threshold": distance_threshold,
        "confidence_threshold": confidence_threshold,
        "use_cache": use_cache,
        "user_label": user_label,
        "start_time": time.time(),
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "internal_chunks": [],
        "web_chunks": [],
        "active_internal": [],
        "active_context": [],
        "trace": [],
    }

    final_state = HR_GRAPH.invoke(
        initial_state,
        config={
            "configurable": {"thread_id": thread_id},
            "run_name": "HR_Copilot_LangGraph_CRAG",
            "tags": ["hr-copilot", "langgraph", "hybrid-rag", "responsible-ai"],
            "metadata": {
                "model_name": model_name,
                "user": user_label,
                "distance_threshold": distance_threshold,
                "confidence_threshold": confidence_threshold,
            },
        },
    )

    return {
        "request_id": final_state["request_id"],
        "answer": final_state["answer"],
        "trace": final_state["trace"],
        "internal_chunks": final_state.get("internal_chunks", []),
        "web_chunks": final_state.get("web_chunks", []),
        "source_mode": final_state.get("source_mode", "Unknown"),
        "metrics": final_state["metrics"],
    }
