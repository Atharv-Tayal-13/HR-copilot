import hashlib
import json
import os
import re
from datetime import datetime

from settings import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE

CACHE_FILE = "cache.json"
METRICS_LOG_FILE = "metrics_log.json"


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _normalize_query(query: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", "", query.lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def make_cache_key(
    query: str,
    model_name: str,
    distance_threshold: float,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> str:
    norm = (
        f"{_normalize_query(query)}|{model_name.strip().lower()}|"
        f"{round(distance_threshold, 2)}|{int(chunk_size)}|{int(chunk_overlap)}"
    )
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def load_cache() -> dict:
    if not os.path.exists(CACHE_FILE):
        return {}
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_cache(cache_data: dict) -> None:
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache_data, f, indent=2)


def lookup_cache(
    query: str,
    model_name: str,
    distance_threshold: float,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict | None:
    cache_data = load_cache()
    key = make_cache_key(
        query,
        model_name,
        distance_threshold,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    entry = cache_data.get(key)
    if not entry:
        return None
    entry["hit_count"] = int(entry.get("hit_count", 0)) + 1
    entry["last_hit_at"] = _now_str()
    cache_data[key] = entry
    save_cache(cache_data)
    return entry


def store_in_cache(
    query: str,
    model_name: str,
    distance_threshold: float,
    payload: dict,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> None:
    cache_data = load_cache()
    key = make_cache_key(
        query,
        model_name,
        distance_threshold,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    metrics_info = payload.get("metrics", {})
    cache_data[key] = {
        "query": query,
        "model_name": model_name,
        "distance_threshold": round(distance_threshold, 2),
        "chunk_size": int(chunk_size),
        "chunk_overlap": int(chunk_overlap),
        "answer": payload.get("answer", ""),
        "source": payload.get("source", "internal_policy"),
        "source_mode": payload.get("source_mode", "Internal Policy"),
        "citations": payload.get("citations", []),
        "internal_chunks": payload.get("internal_chunks", []),
        "web_chunks": payload.get("web_chunks", []),
        "confidence_pct": metrics_info.get("confidence_pct", 90),
        "saved_prompt_tokens": metrics_info.get("prompt_tokens", 0),
        "saved_completion_tokens": metrics_info.get("completion_tokens", 0),
        "hit_count": 0,
        "created_at": _now_str(),
        "last_hit_at": None,
    }
    save_cache(cache_data)


def clear_cache() -> None:
    save_cache({})


def import_cache_json(json_str: str) -> int:
    incoming = json.loads(json_str)
    if not isinstance(incoming, dict):
        raise ValueError("Cache JSON must be a dictionary of cached entries.")
    existing = load_cache()
    added = 0
    for k, v in incoming.items():
        if isinstance(v, dict) and "answer" in v:
            existing[k] = v
            added += 1
    save_cache(existing)
    return added


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int, model_name: str) -> tuple[float, float]:
    """Return (actual_cost_usd, baseline_gpt4o_cost_usd)."""
    baseline = (prompt_tokens / 1_000_000) * 2.50 + (completion_tokens / 1_000_000) * 10.00
    m = model_name.lower()
    if ":free" in m or m == "openrouter/free":
        actual = 0.0
    else:
        actual = (prompt_tokens / 1_000_000) * 0.15 + (completion_tokens / 1_000_000) * 0.60
    return round(actual, 6), round(baseline, 6)


def load_metrics_log() -> list[dict]:
    if not os.path.exists(METRICS_LOG_FILE):
        return []
    try:
        with open(METRICS_LOG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def save_metrics_log(records: list[dict]) -> None:
    with open(METRICS_LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)


def clear_metrics_log() -> None:
    save_metrics_log([])


def append_request_log(record: dict) -> str:
    records = load_metrics_log()
    req_id = f"REQ-{len(records) + 1:04d}"
    entry = {"id": req_id, "timestamp": _now_str(), **record}
    records.append(entry)
    save_metrics_log(records)
    return req_id


def update_human_review(request_id: str, status: str, notes: str = "") -> bool:
    records = load_metrics_log()
    for rec in records:
        if rec.get("id") == request_id:
            rec["human_review_status"] = status
            rec["reviewer_notes"] = notes
            rec["reviewed_at"] = _now_str()
            save_metrics_log(records)
            return True
    return False


def compute_dashboard_summary(records: list[dict], cache_data: dict) -> dict:
    total = len(records)
    if total == 0:
        return {
            "total_requests": 0,
            "accuracy_pct": 100.0,
            "avg_latency_sec": 0.0,
            "avg_cost_usd": 0.0,
            "total_saved_usd": 0.0,
            "avg_security_score": 100.0,
            "avg_confidence_pct": 0.0,
            "cache_hit_rate_pct": 0.0,
            "hallucination_rate_pct": 0.0,
            "blocked_threats": 0,
            "pending_reviews": 0,
            "approved_reviews": 0,
            "rejected_reviews": 0,
            "avg_prompt_tokens": 0,
            "cached_entries": len(cache_data),
        }

    avg_latency = round(sum(r.get("total_latency_sec", 0.0) for r in records) / total, 2)
    avg_cost = sum(r.get("cost_usd", 0.0) for r in records) / total
    total_saved = sum(
        max(0.0, r.get("baseline_cost_usd", 0.0) - r.get("cost_usd", 0.0)) for r in records
    )
    avg_sec = round(sum(r.get("security_score", 100) for r in records) / total, 1)
    avg_conf = round(sum(r.get("confidence_pct", 0) for r in records) / total, 1)
    cache_hits = sum(1 for r in records if r.get("cache_hit"))
    cache_hit_rate = round((cache_hits / total) * 100, 1)
    blocked = sum(1 for r in records if r.get("security_blocked"))

    non_blocked = [r for r in records if not r.get("security_blocked")]
    if non_blocked:
        hal_passed = sum(1 for r in non_blocked if r.get("hallucination_passed", True))
        hal_flagged = sum(1 for r in non_blocked if not r.get("hallucination_passed", True))
        hal_rate = round((hal_flagged / len(non_blocked)) * 100, 1)
        auto_acc = (hal_passed / len(non_blocked)) * 100
    else:
        hal_rate = 0.0
        auto_acc = 100.0

    approved = sum(1 for r in records if r.get("human_review_status") == "Approved")
    rejected = sum(1 for r in records if r.get("human_review_status") == "Rejected")
    pending = sum(1 for r in records if r.get("human_review_status") == "Pending Review")

    if approved + rejected > 0:
        human_acc = (approved / (approved + rejected)) * 100
        accuracy_pct = round((auto_acc + human_acc) / 2, 1)
    else:
        accuracy_pct = round(auto_acc, 1)

    avg_prompt_tok = int(sum(r.get("prompt_tokens", 0) for r in records) / total)

    return {
        "total_requests": total,
        "accuracy_pct": accuracy_pct,
        "avg_latency_sec": avg_latency,
        "avg_cost_usd": round(avg_cost, 6),
        "total_saved_usd": round(total_saved, 5),
        "avg_security_score": avg_sec,
        "avg_confidence_pct": avg_conf,
        "cache_hit_rate_pct": cache_hit_rate,
        "hallucination_rate_pct": hal_rate,
        "blocked_threats": blocked,
        "pending_reviews": pending,
        "approved_reviews": approved,
        "rejected_reviews": rejected,
        "avg_prompt_tokens": avg_prompt_tok,
        "cached_entries": len(cache_data),
    }
