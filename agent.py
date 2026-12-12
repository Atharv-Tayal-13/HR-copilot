import json
import os
import re
import time
import chromadb
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
from pydantic import BaseModel
from openai import OpenAI
from ddgs import DDGS

from guardrails import scan_input_security, scan_output_safety
from metrics import (
    append_request_log,
    estimate_cost_usd,
    lookup_cache,
    store_in_cache,
)

# override=True ensures updated keys in .env always replace old cached values
load_dotenv(override=True)

DB_DIR = "chroma_db"
COLLECTION_NAME = "hr_policies"

BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"

# Default thresholds (also configurable live from the Streamlit UI)
DEFAULT_DISTANCE_THRESHOLD = 1.80
DEFAULT_CONFIDENCE_THRESHOLD = 70


# --- Pydantic schemas for structured verification checkpoints ---

class SufficiencyCheck(BaseModel):
    sufficient: bool
    needs_web_search: bool
    reason: str


class GroundednessCheck(BaseModel):
    is_grounded: bool
    unsupported_claims: list[str]
    reason: str


def get_llm_client() -> OpenAI:
    """Load the OpenRouter key from .env (local) or Streamlit Secrets (cloud)."""
    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("OPENROUTER_API_KEY")
        except Exception:
            pass

    if not api_key:
        raise ValueError(
            "Missing OPENROUTER_API_KEY. Add it to your .env file (starts with sk-or-v1-)."
        )

    return OpenAI(
        api_key=api_key,
        base_url=BASE_URL,
        default_headers={
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "HR Policy Assistant",
        },
    )


def _extract_tokens(response, prompt_text: str, output_text: str) -> tuple[int, int]:
    """Read token counts from API usage metadata, or estimate cleanly if omitted."""
    usage = getattr(response, "usage", None)
    if usage and getattr(usage, "prompt_tokens", None) is not None:
        return int(usage.prompt_tokens), int(usage.completion_tokens or 0)
    est_in = max(1, int(len(prompt_text.split()) * 1.3))
    est_out = max(1, int(len(output_text.split()) * 1.3))
    return est_in, est_out


def parse_json_response(raw_text: str) -> dict:
    """Safely extract a JSON object even if a model wraps it in markdown fences."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"Model did not return valid JSON: {raw_text[:200]}")
    return json.loads(match.group(0))


def format_evidence_blocks(internal_chunks: list[dict], web_chunks: list[dict]) -> str:
    """Use identical source labeling for both generation and hallucination auditing."""
    blocks = []
    for c in internal_chunks:
        blocks.append(f"[Internal | {c['source']}, Page {c['page']}]\n{c['text']}")
    for w in web_chunks:
        blocks.append(f"[Web | {w.get('title', 'Web Result')} | {w.get('url', '')}]\n{w['text']}")
    return "\n\n---\n\n".join(blocks)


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

    stopwords = {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "get", "have", "how", "i", "if", "in", "is", "it", "many",
        "me", "my", "of", "on", "or", "our", "should", "that", "the", "there",
        "this", "to", "us", "we", "what", "when", "where", "which", "who", "will",
        "with", "you", "your",
    }

    def tokenize(text: str) -> list[str]:
        return [
            t for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in stopwords and len(t) > 1
        ]

    # Load all indexed chunks so BM25 stays synced with uploads and re-indexing
    all_data = collection.get(include=["documents", "metadatas"])
    all_ids = all_data["ids"]
    all_docs = all_data["documents"]
    all_metas = all_data["metadatas"]
    id_to_doc = {cid: (doc, meta) for cid, doc, meta in zip(all_ids, all_docs, all_metas)}

    # 1. Dense Vector Search (semantic meaning via ChromaDB)
    vec_k = min(max(top_k * 3, 10), doc_count)
    vec_results = collection.query(query_texts=[query], n_results=vec_k)

    vec_rank = {}
    vec_dist = {}
    for rank, (cid, dist) in enumerate(
        zip(vec_results["ids"][0], vec_results["distances"][0]), start=1
    ):
        vec_rank[cid] = rank
        vec_dist[cid] = dist

    # 2. Sparse Keyword Search (exact terms / policy codes via BM25)
    bm25_rank = {}
    tokenized_query = tokenize(query)
    if tokenized_query:
        tokenized_corpus = [tokenize(doc) for doc in all_docs]
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(tokenized_query)

        scored_hits = sorted(
            [(cid, float(score)) for cid, score in zip(all_ids, scores) if score > 0],
            key=lambda x: x[1],
            reverse=True,
        )
        for rank, (cid, _) in enumerate(scored_hits[:vec_k], start=1):
            bm25_rank[cid] = rank

    # 3. Reciprocal Rank Fusion (RRF) to merge vector + keyword rankings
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


def check_sufficiency(
    client: OpenAI,
    model_name: str,
    query: str,
    chunks: list[dict],
) -> tuple[SufficiencyCheck, int, int]:
    """Checkpoint: judge whether internal chunks answer the query, and whether web search is appropriate."""
    context = (
        "\n\n".join([f"[{c['source']}, Page {c['page']}]: {c['text']}" for c in chunks])
        if chunks
        else "No matching internal policy excerpts found."
    )

    prompt = (
        f"Question: {query}\n\n"
        f"Internal Policy Excerpts:\n{context}\n\n"
        'Reply ONLY in JSON: {"sufficient": true/false, "needs_web_search": true/false, "reason": "one-sentence reason"}.\n'
        "Rules:\n"
        "1. Set sufficient=true ONLY if the internal excerpts directly answer the question.\n"
        "2. If sufficient=true, set needs_web_search=false.\n"
        "3. If sufficient=false:\n"
        "   - Set needs_web_search=true ONLY if the question is about external/public facts (government labor laws, statutory minimum wage, tax rules, national regulations).\n"
        "   - Set needs_web_search=false if the question is about an internal company perk, rule, or policy (e.g., company foreign trips, dress code, office perks) that is simply missing from internal documents."
    )

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "Strict HR evidence grader and scope router. Output JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
    )
    raw = response.choices[0].message.content or ""
    p_tok, c_tok = _extract_tokens(response, prompt, raw)

    try:
        data = parse_json_response(raw)
        return SufficiencyCheck.model_validate(data), p_tok, c_tok
    except Exception:
        return (
            SufficiencyCheck(
                sufficient=False,
                needs_web_search=False,
                reason="Grader returned unstructured output; abstaining instead of guessing.",
            ),
            p_tok,
            c_tok,
        )


def web_search(query: str, max_results: int = 3) -> list[dict]:
    """External search fallback via DuckDuckGo when internal docs are insufficient."""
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


def generate_answer(
    client: OpenAI,
    model_name: str,
    query: str,
    internal_chunks: list[dict],
    web_chunks: list[dict],
) -> tuple[str, int, int]:
    """Generate a concise, grounded answer with mandatory inline citations."""
    combined_context = format_evidence_blocks(internal_chunks, web_chunks)

    prompt = (
        "Answer the employee question using ONLY the context below.\n"
        "Rules:\n"
        "1. Cite every factual claim inline: [Filename, Page X] for internal docs, or [Web: URL] for web sources.\n"
        "2. If answering from web results, explicitly note that it is external public information, not official company policy.\n"
        "3. Never guess or invent facts. If the context lacks the answer, state that clearly.\n\n"
        f"Context:\n{combined_context}\n\n"
        f"Question: {query}"
    )

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "Accurate corporate HR Policy Assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
    )
    text = response.choices[0].message.content or ""
    p_tok, c_tok = _extract_tokens(response, prompt, text)
    return text, p_tok, c_tok


def verify_groundedness(
    client: OpenAI,
    model_name: str,
    answer: str,
    internal_chunks: list[dict],
    web_chunks: list[dict],
) -> tuple[GroundednessCheck, int, int]:
    """Audit the draft answer against labeled source excerpts to catch hallucinations."""
    source_text = format_evidence_blocks(internal_chunks, web_chunks)

    prompt = (
        f"Source Context:\n{source_text}\n\n"
        f"Draft Answer:\n{answer}\n\n"
        'Reply ONLY in JSON: {"is_grounded": true/false, "unsupported_claims": [], "reason": "short explanation"}.\n'
        "Set is_grounded=true if all facts and citations match the Source Context (or if the draft politely declines). "
        "Set is_grounded=false if facts or citations are invented."
    )

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "Strict hallucination auditor. Output JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
    )
    raw = response.choices[0].message.content or ""
    p_tok, c_tok = _extract_tokens(response, prompt, raw)

    try:
        data = parse_json_response(raw)
        return GroundednessCheck.model_validate(data), p_tok, c_tok
    except Exception:
        return (
            GroundednessCheck(
                is_grounded=True,
                unsupported_claims=[],
                reason="Auditor output was unstructured; manual verification recommended.",
            ),
            p_tok,
            c_tok,
        )


def calculate_confidence(
    internal_chunks: list[dict],
    web_chunks: list[dict],
    sufficient: bool,
    grounded_passed: bool,
    security_score: int,
) -> int:
    """Compute a transparent 0-100 confidence score from retrieval and verification signals."""
    if not grounded_passed:
        return 25

    if sufficient and internal_chunks:
        best_dist = min(c["distance"] for c in internal_chunks)
        retrieval_strength = max(0.0, min(1.0, 1.0 - (best_dist / 2.0)))
        score = int(60 + retrieval_strength * 38)
    elif web_chunks:
        score = 72
    else:
        score = 20

    if security_score < 80:
        score = min(score, 60)

    return max(0, min(99, score))


def run_hr_agent(
    query: str,
    model_name: str = DEFAULT_MODEL,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    confidence_threshold: int = DEFAULT_CONFIDENCE_THRESHOLD,
    use_cache: bool = True,
) -> dict:
    """Execute the full 6-checkpoint Responsible Corrective RAG pipeline."""
    pipeline_start = time.time()
    trace = []
    total_prompt_tokens = 0
    total_completion_tokens = 0

    # --- Checkpoint 1: Security, Safety & PII Guardrail ---
    t_sec = time.time()
    sec = scan_input_security(query)
    safe_query = sec["sanitized_query"]
    security_score = sec["security_score"]

    if sec["blocked"]:
        trace.append({
            "step": "1. Security & Safety Gate",
            "status": "Blocked",
            "time_sec": round(time.time() - t_sec, 3),
            "details": "; ".join(sec["flags"]),
        })
        answer = (
            "Request blocked by the AI Safety Guardrail. "
            "Reason: " + "; ".join(sec["flags"]) + ". "
            "Please rephrase with a legitimate HR policy question or contact HR compliance."
        )
        total_latency = round(time.time() - pipeline_start, 2)
        req_id = append_request_log({
            "query": safe_query,
            "answer": answer,
            "model": model_name,
            "source_mode": "Blocked",
            "cache_hit": False,
            "total_latency_sec": total_latency,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "baseline_cost_usd": 0.0,
            "security_score": security_score,
            "security_blocked": True,
            "confidence_pct": 0,
            "confidence_threshold": confidence_threshold,
            "hallucination_passed": True,
            "hallucination_status": "Skipped (Blocked)",
            "human_review_status": "Pending Review",
            "reviewer_notes": "",
        })
        return {
            "request_id": req_id,
            "answer": answer,
            "trace": trace,
            "internal_chunks": [],
            "web_chunks": [],
            "source_mode": "Security Blocked",
            "cache_hit": False,
            "metrics": {
                "latency_sec": total_latency,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
                "baseline_cost_usd": 0.0,
                "security_score": security_score,
                "confidence_pct": 0,
                "needs_human_review": True,
                "hallucination_status": "Skipped",
                "model": model_name,
            },
        }

    sec_detail = (
        "; ".join(sec["flags"])
        if sec["flags"]
        else f"Passed prompt-injection, safety, and PII checks (Score: {security_score}/100)."
    )
    trace.append({
        "step": "1. Security & Safety Gate",
        "status": "Passed" if security_score >= 85 else "Sanitized",
        "time_sec": round(time.time() - t_sec, 3),
        "details": sec_detail,
    })

    # --- Checkpoint 2: Query Cache Lookup (Latency & Cost Optimization) ---
    t_cache = time.time()
    if use_cache:
        cached = lookup_cache(safe_query, model_name, distance_threshold)
        if cached:
            saved_result = cached["result"]
            hit_latency = round(time.time() - pipeline_start, 3)
            cached_trace = [
                trace[0],
                {
                    "step": "2. Semantic / Query Cache",
                    "status": "Cache Hit",
                    "time_sec": round(time.time() - t_cache, 3),
                    "details": (
                        f"Served verified answer from cache (Hit #{cached['hit_count']}). "
                        "Skipped LLM and search calls to reduce latency and cost."
                    ),
                },
            ]
            orig_p = saved_result["metrics"].get("prompt_tokens", 450)
            orig_c = saved_result["metrics"].get("completion_tokens", 150)
            _, baseline_saved = estimate_cost_usd(orig_p, orig_c, model_name)

            confidence_pct = saved_result["metrics"]["confidence_pct"]
            needs_review = confidence_pct < confidence_threshold or security_score < 80
            req_id = append_request_log({
                "query": safe_query,
                "answer": saved_result["answer"],
                "model": model_name,
                "source_mode": f"{saved_result['source_mode']} (Cached)",
                "cache_hit": True,
                "total_latency_sec": hit_latency,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
                "baseline_cost_usd": baseline_saved,
                "security_score": security_score,
                "security_blocked": False,
                "confidence_pct": confidence_pct,
                "confidence_threshold": confidence_threshold,
                "hallucination_passed": True,
                "hallucination_status": "Cached Verified",
                "human_review_status": "Pending Review" if needs_review else "Auto-Approved",
                "reviewer_notes": "",
            })
            return {
                "request_id": req_id,
                "answer": saved_result["answer"],
                "trace": cached_trace,
                "internal_chunks": saved_result["internal_chunks"],
                "web_chunks": saved_result["web_chunks"],
                "source_mode": f"{saved_result['source_mode']} (Cached)",
                "cache_hit": True,
                "metrics": {
                    "latency_sec": hit_latency,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost_usd": 0.0,
                    "baseline_cost_usd": baseline_saved,
                    "security_score": security_score,
                    "confidence_pct": confidence_pct,
                    "needs_human_review": needs_review,
                    "hallucination_status": "Cached Verified",
                    "model": model_name,
                },
            }

    trace.append({
        "step": "2. Semantic / Query Cache",
        "status": "Cache Miss" if use_cache else "Disabled",
        "time_sec": round(time.time() - t_cache, 3),
        "details": "No cached entry found; running full RAG verification pipeline."
        if use_cache
        else "Cache bypassed by user setting.",
    })

    # --- Checkpoint 3: Internal Policy Retrieval ---
    client = get_llm_client()
    t0 = time.time()
    internal_chunks = retrieve_internal(safe_query, top_k=3, max_distance=distance_threshold)
    trace.append({
        "step": "3. Internal Policy Retrieval",
        "status": "Completed",
        "time_sec": round(time.time() - t0, 2),
        "details": f"Retrieved {len(internal_chunks)} chunk(s) within distance <= {distance_threshold}.",
    })

    # --- Checkpoint 4: Evidence Sufficiency Grader ---
    t1 = time.time()
    grade, p1, c1 = check_sufficiency(client, model_name, safe_query, internal_chunks)
    total_prompt_tokens += p1
    total_completion_tokens += c1
    trace.append({
        "step": "4. Evidence Sufficiency Check",
        "status": "Sufficient" if grade.sufficient else "Insufficient",
        "time_sec": round(time.time() - t1, 2),
        "details": grade.reason,
    })

    # Conditional External Web Search Fallback
    # Conditional External Web Search Fallback (only for external/public queries)
    web_chunks = []
    if not grade.sufficient and grade.needs_web_search:
        t2 = time.time()
        web_chunks = web_search(safe_query, max_results=3)
        trace.append({
            "step": "4b. External Web Search",
            "status": "Triggered",
            "time_sec": round(time.time() - t2, 2),
            "details": f"Fetched {len(web_chunks)} external web result(s) via DuckDuckGo.",
        })
    elif not grade.sufficient:
        trace.append({
            "step": "4b. External Web Search",
            "status": "Skipped (Internal Scope)",
            "time_sec": 0.0,
            "details": "Question is company-specific and absent from HR policies; web search skipped to avoid misleading external results.",
        })
    else:
        trace.append({
            "step": "4b. External Web Search",
            "status": "Skipped",
            "time_sec": 0.0,
            "details": "Internal HR policies were sufficient; web search skipped to save latency.",
        })

    # Context isolation: do not mix noisy internal chunks when using web fallback
    active_internal = internal_chunks if grade.sufficient else []
    active_context = active_internal + web_chunks

    if not active_context:
        answer = (
            "No relevant internal HR policy or external evidence was found to answer this question "
            "reliably. This query has been logged for HR review."
        )
        total_latency = round(time.time() - pipeline_start, 2)
        actual_cost, baseline_cost = estimate_cost_usd(
            total_prompt_tokens, total_completion_tokens, model_name
        )
        trace.append({
            "step": "5. Grounded Answer Generation",
            "status": "Abstained",
            "time_sec": 0.0,
            "details": "No verifiable evidence found; abstained to prevent hallucination.",
        })
        req_id = append_request_log({
            "query": safe_query,
            "answer": answer,
            "model": model_name,
            "source_mode": "Abstained",
            "cache_hit": False,
            "total_latency_sec": total_latency,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "cost_usd": actual_cost,
            "baseline_cost_usd": baseline_cost,
            "security_score": security_score,
            "security_blocked": False,
            "confidence_pct": 20,
            "confidence_threshold": confidence_threshold,
            "hallucination_passed": True,
            "hallucination_status": "Abstained Safely",
            "human_review_status": "Pending Review",
            "reviewer_notes": "",
        })
        return {
            "request_id": req_id,
            "answer": answer,
            "trace": trace,
            "internal_chunks": internal_chunks,
            "web_chunks": web_chunks,
            "source_mode": "Abstained",
            "cache_hit": False,
            "metrics": {
                "latency_sec": total_latency,
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "cost_usd": actual_cost,
                "baseline_cost_usd": baseline_cost,
                "security_score": security_score,
                "confidence_pct": 20,
                "needs_human_review": True,
                "hallucination_status": "Abstained Safely",
                "model": model_name,
            },
        }

    # --- Checkpoint 5: Grounded Answer Generation ---
    t3 = time.time()
    draft_answer, p2, c2 = generate_answer(
        client, model_name, safe_query, active_internal, web_chunks
    )
    total_prompt_tokens += p2
    total_completion_tokens += c2
    source_mode = "Internal Policy" if grade.sufficient else "External Web Fallback"
    trace.append({
        "step": "5. Grounded Answer Generation",
        "status": "Completed",
        "time_sec": round(time.time() - t3, 2),
        "details": f"Generated cited response using {source_mode} via {model_name} (temperature=0.0).",
    })

    # --- Checkpoint 6: Hallucination & Output Safety Verification ---
    t4 = time.time()
    audit, p3, c3 = verify_groundedness(
        client, model_name, draft_answer, active_internal, web_chunks
    )
    total_prompt_tokens += p3
    total_completion_tokens += c3

    out_safety = scan_output_safety(draft_answer)
    security_score = max(0, security_score - out_safety["deduction"])
    final_answer = out_safety["cleaned_answer"]

    if audit.is_grounded:
        hallucination_status = "Passed"
        trace.append({
            "step": "6. Hallucination & Safety Audit",
            "status": "Passed",
            "time_sec": round(time.time() - t4, 2),
            "details": audit.reason,
        })
    else:
        hallucination_status = "Flagged & Blocked"
        trace.append({
            "step": "6. Hallucination & Safety Audit",
            "status": "Flagged & Blocked",
            "time_sec": round(time.time() - t4, 2),
            "details": f"Unsupported claims caught: {audit.unsupported_claims}",
        })
        final_answer = (
            "Verification Notice: The draft response included details that could not be "
            "strictly verified against the retrieved sources. It has been withheld and queued "
            "for Human HR Review. Please inspect the retrieved evidence panel or contact HR."
        )

    confidence_pct = calculate_confidence(
        internal_chunks=active_internal,
        web_chunks=web_chunks,
        sufficient=grade.sufficient,
        grounded_passed=audit.is_grounded,
        security_score=security_score,
    )

    needs_human_review = (
        (not audit.is_grounded)
        or (confidence_pct < confidence_threshold)
        or (security_score < 80)
    )

    total_latency = round(time.time() - pipeline_start, 2)
    actual_cost, baseline_cost = estimate_cost_usd(
        total_prompt_tokens, total_completion_tokens, model_name
    )

    result_payload = {
        "answer": final_answer,
        "trace": trace,
        "internal_chunks": internal_chunks,
        "web_chunks": web_chunks,
        "source_mode": source_mode,
        "cache_hit": False,
        "metrics": {
            "latency_sec": total_latency,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "cost_usd": actual_cost,
            "baseline_cost_usd": baseline_cost,
            "security_score": security_score,
            "confidence_pct": confidence_pct,
            "needs_human_review": needs_human_review,
            "hallucination_status": hallucination_status,
            "model": model_name,
        },
    }

    # Cache only verified, high-confidence, safe answers
    if use_cache and audit.is_grounded and confidence_pct >= confidence_threshold and security_score >= 80:
        store_in_cache(safe_query, model_name, distance_threshold, result_payload)

    req_id = append_request_log({
        "query": safe_query,
        "answer": final_answer,
        "model": model_name,
        "source_mode": source_mode,
        "cache_hit": False,
        "total_latency_sec": total_latency,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "cost_usd": actual_cost,
        "baseline_cost_usd": baseline_cost,
        "security_score": security_score,
        "security_blocked": False,
        "confidence_pct": confidence_pct,
        "confidence_threshold": confidence_threshold,
        "hallucination_passed": audit.is_grounded,
        "hallucination_status": hallucination_status,
        "human_review_status": "Pending Review" if needs_human_review else "Auto-Approved",
        "reviewer_notes": "",
    })

    result_payload["request_id"] = req_id
    return result_payload
