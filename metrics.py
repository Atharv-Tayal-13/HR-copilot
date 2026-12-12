import hashlib
import json
import os
from datetime import datetime

CACHE_FILE = "cache.json"
METRICS_FILE = "metrics_log.json"

# Reference commercial baseline rate (per 1M tokens) to quantify cost optimization savings
BASELINE_INPUT_PER_1M = 2.50   # Standard flagship model input rate
BASELINE_OUTPUT_PER_1M = 10.00  # Standard flagship model output rate


def _read_json(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write_json(path: str, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# --- Query Cache (reduces latency and API cost on repeated HR questions) ---

def normalize_query(query: str) -> str:
    """Normalize punctuation and casing so minor variations still hit the cache."""
    cleaned = " ".join(query.lower().strip().split())
    cleaned = cleaned.rstrip("?.!")
    return cleaned


def query_cache_key(query: str, model_name: str, distance_threshold: float) -> str:
    raw = f"{normalize_query(query)}|{model_name}|{round(distance_threshold, 2)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def load_cache() -> dict:
    return _read_json(CACHE_FILE, {})


def save_cache(cache_data: dict) -> None:
    _write_json(CACHE_FILE, cache_data)


def lookup_cache(query: str, model_name: str, distance_threshold: float) -> dict | None:
    cache = load_cache()
    key = query_cache_key(query, model_name, distance_threshold)
    entry = cache.get(key)
    if entry:
        entry["hit_count"] = entry.get("hit_count", 0) + 1
        entry["last_hit_at"] = datetime.now().isoformat(timespec="seconds")
        cache[key] = entry
        save_cache(cache)
        return entry
    return None


def store_in_cache(query: str, model_name: str, distance_threshold: float, result: dict) -> None:
    cache = load_cache()
    key = query_cache_key(query, model_name, distance_threshold)
    cache[key] = {
        "query": query,
        "normalized_query": normalize_query(query),
        "model_name": model_name,
        "hit_count": 0,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "last_hit_at": None,
        "result": result,
    }
    save_cache(cache)


def import_cache_json(raw_json_str: str) -> int:
    """Merge an uploaded cache JSON file into the local cache store."""
    incoming = json.loads(raw_json_str)
    if not isinstance(incoming, dict):
        raise ValueError("Cache JSON must be an object mapping cache keys to entries.")
    current = load_cache()
    added = 0
    for k, v in incoming.items():
        if isinstance(v, dict) and "result" in v:
            current[k] = v
            added += 1
    save_cache(current)
    return added


def clear_cache() -> None:
    save_cache({})


# --- Telemetry & Human Review Log ---

def load_metrics_log() -> list[dict]:
    return _read_json(METRICS_FILE, [])


def save_metrics_log(records: list[dict]) -> None:
    _write_json(METRICS_FILE, records)


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int, model_name: str) -> tuple[float, float]:
    """Return (actual_cost_usd, baseline_cost_usd) for cost optimization tracking."""
    baseline = (
        (prompt_tokens / 1_000_000) * BASELINE_INPUT_PER_1M
        + (completion_tokens / 1_000_000) * BASELINE_OUTPUT_PER_1M
    )
    if ":free" in model_name or model_name == "openrouter/free":
        actual = 0.0
    else:
        actual = (prompt_tokens / 1_000_000) * 0.15 + (completion_tokens / 1_000_000) * 0.60
    return round(actual, 6), round(baseline, 6)


def append_request_log(record: dict) -> str:
    """Persist telemetry for every user request so the Governance Dashboard stays live."""
    records = load_metrics_log()
    req_id = f"REQ-{len(records) + 1:04d}"
    record["id"] = req_id
    record["timestamp"] = datetime.now().isoformat(timespec="seconds")
    records.append(record)
    save_metrics_log(records)
    return req_id


def update_human_review(req_id: str, status: str, reviewer_notes: str = "") -> bool:
    """Update the Human-in-the-Loop review verdict for a logged request."""
    records = load_metrics_log()
    for rec in records:
        if rec.get("id") == req_id:
            rec["human_review_status"] = status
            rec["reviewer_notes"] = reviewer_notes
            rec["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
            save_metrics_log(records)
            return True
    return False


def clear_metrics_log() -> None:
    save_metrics_log([])


def compute_dashboard_summary(records: list[dict], cache_data: dict) -> dict:
    """Aggregate KPIs for the Governance & Responsible AI Dashboard."""
    total = len(records)
    if total == 0:
        return {
            "total_requests": 0,
            "accuracy_pct": 0.0,
            "avg_latency_sec": 0.0,
            "avg_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "total_saved_usd": 0.0,
            "avg_security_score": 100.0,
            "avg_confidence_pct": 0.0,
            "cache_hit_rate_pct": 0.0,
            "hallucination_rate_pct": 0.0,
            "pending_reviews": 0,
            "approved_reviews": 0,
            "rejected_reviews": 0,
            "blocked_threats": 0,
            "avg_prompt_tokens": 0,
            "cached_entries": len(cache_data),
        }

    grounded_passed = sum(1 for r in records if r.get("hallucination_passed", False))
    hallucination_flagged = sum(
        1 for r in records if r.get("hallucination_status") == "Flagged & Blocked"
    )
    cache_hits = sum(1 for r in records if r.get("cache_hit", False))
    blocked_threats = sum(1 for r in records if r.get("security_blocked", False))

    human_reviewed = [r for r in records if r.get("human_review_status") in ("Approved", "Rejected")]
    if human_reviewed:
        human_approved = sum(1 for r in human_reviewed if r.get("human_review_status") == "Approved")
        accuracy_pct = round(
            0.5 * (grounded_passed / total * 100) + 0.5 * (human_approved / len(human_reviewed) * 100),
            1,
        )
    else:
        accuracy_pct = round((grounded_passed / total) * 100, 1)

    total_cost = sum(r.get("cost_usd", 0.0) for r in records)
    total_baseline = sum(r.get("baseline_cost_usd", 0.0) for r in records)

    return {
        "total_requests": total,
        "accuracy_pct": accuracy_pct,
        "avg_latency_sec": round(sum(r.get("total_latency_sec", 0.0) for r in records) / total, 2),
        "avg_cost_usd": round(total_cost / total, 6),
        "total_cost_usd": round(total_cost, 6),
        "total_saved_usd": round(max(0.0, total_baseline - total_cost), 6),
        "avg_security_score": round(sum(r.get("security_score", 100) for r in records) / total, 1),
        "avg_confidence_pct": round(sum(r.get("confidence_pct", 0) for r in records) / total, 1),
        "cache_hit_rate_pct": round((cache_hits / total) * 100, 1),
        "hallucination_rate_pct": round((hallucination_flagged / total) * 100, 1),
        "pending_reviews": sum(1 for r in records if r.get("human_review_status") == "Pending Review"),
        "approved_reviews": sum(1 for r in records if r.get("human_review_status") == "Approved"),
        "rejected_reviews": sum(1 for r in records if r.get("human_review_status") == "Rejected"),
        "blocked_threats": blocked_threats,
        "avg_prompt_tokens": int(sum(r.get("prompt_tokens", 0) for r in records) / total),
        "cached_entries": len(cache_data),
    }
