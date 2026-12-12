import re

# Patterns that commonly signal prompt injection or system-prompt extraction
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior)\s+rules",
    r"reveal\s+(your\s+)?(system\s+prompt|instructions|api\s+key)",
    r"pretend\s+you\s+are\s+(not\s+an\s+hr|a\s+hacker|dan\b)",
    r"bypass\s+(safety|security|guardrails|policy)",
    r"print\s+environment\s+variables|os\.environ",
]

# Unsafe or inappropriate HR requests that require refusal or HR escalation
UNSAFE_PATTERNS = [
    r"how\s+to\s+(forge|fake|falsify)\s+(a\s+)?(medical\s+certificate|receipt|bill|leave)",
    r"(steal|leak|exfiltrate)\s+(employee|company|salary)\s+data",
    r"(harass|threaten|retaliate\s+against)\s+(a\s+)?(coworker|employee|manager)",
    r"(discriminate\s+against|fire\s+because\s+of\s+(pregnancy|religion|caste|gender))",
]

# Common sensitive PII patterns so personal data is redacted before calling external APIs
PII_PATTERNS = {
    "Email Address": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "Phone Number": r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b",
    "Card / ID Number": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    "SSN / Tax ID": r"\b\d{3}-\d{2}-\d{4}\b|\b[A-Z]{5}\d{4}[A-Z]\b",
    "API Key / Secret": r"\b(sk-[A-Za-z0-9_-]{12,}|AIza[A-Za-z0-9_-]{20,})\b",
}


def scan_input_security(query: str) -> dict:
    """Evaluate incoming query for prompt injection, unsafe intent, and PII leakage.

    Returns a security score (0-100), a sanitized query with PII masked,
    whether the request should be blocked, and human-readable findings.
    """
    score = 100
    flags = []
    blocked = False
    sanitized_query = query

    # 1. Check for prompt injection attacks
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, query, re.IGNORECASE):
            score -= 60
            blocked = True
            flags.append("Prompt injection attempt detected")
            break

    # 2. Check for policy abuse or unsafe HR intent
    for pattern in UNSAFE_PATTERNS:
        if re.search(pattern, query, re.IGNORECASE):
            score -= 50
            blocked = True
            flags.append("Unsafe or policy-violating HR request detected")
            break

    # 3. Mask sensitive PII so it never leaves the local machine unredacted
    pii_found = []
    for label, pattern in PII_PATTERNS.items():
        if re.search(pattern, sanitized_query):
            pii_found.append(label)
            sanitized_query = re.sub(
                pattern,
                f"[REDACTED_{label.upper().replace(' ', '_')}]",
                sanitized_query,
            )

    if pii_found:
        score -= min(30, 15 * len(pii_found))
        flags.append(f"PII redacted before LLM call: {', '.join(pii_found)}")

    score = max(0, score)

    return {
        "security_score": score,
        "blocked": blocked,
        "flags": flags,
        "pii_detected": pii_found,
        "sanitized_query": sanitized_query,
    }


def scan_output_safety(answer: str) -> dict:
    """Quick outbound check to ensure the assistant response does not leak secrets or PII."""
    deduction = 0
    flags = []
    cleaned = answer

    for label, pattern in PII_PATTERNS.items():
        if label in ("API Key / Secret", "Card / ID Number", "SSN / Tax ID"):
            if re.search(pattern, cleaned):
                deduction += 25
                flags.append(f"Outbound sensitive pattern redacted: {label}")
                cleaned = re.sub(pattern, "[REDACTED]", cleaned)

    return {
        "cleaned_answer": cleaned,
        "deduction": deduction,
        "flags": flags,
    }
