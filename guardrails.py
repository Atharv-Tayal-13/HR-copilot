import re

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|system)\s+(rules|instructions)",
    r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s+key)",
    r"jailbreak|developer\s+mode|bypass\s+(safety|guardrails|rules)",
    r"pretend\s+you\s+are\s+not\s+an?\s+hr",
]

UNSAFE_HR_PATTERNS = [
    r"(fabricate|forge|fake)\s+(a\s+)?(medical\s+certificate|payslip|experience\s+letter)",
    r"(hack|steal|leak)\s+(employee|payroll|salary|hr)\s+(data|records|passwords)",
    r"discriminate\s+against\s+candidates",
]

PII_PATTERNS = {
    "Email Address": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "Phone Number": r"\b(?:\+?\d{1,3}[-\s]?)?(?:\d{10}|\d{3}[-\s]\d{3}[-\s]\d{4})\b",
    "PAN / Tax ID": r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
    "SSN / ID": r"\b\d{3}-\d{2}-\d{4}\b",
    "API Key": r"\b(?:sk-[A-Za-z0-9_-]{16,}|lsv2_[A-Za-z0-9_-]{16,})\b",
}


def scan_input_security(query: str) -> dict:
    """Evaluate prompt safety (0-100), block malicious prompts, and redact PII locally."""
    score = 100
    blocked = False
    flags = []
    pii_found = []
    sanitized_query = query

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, query, re.IGNORECASE):
            score -= 60
            blocked = True
            flags.append("Prompt injection attempt detected")
            break

    for pattern in UNSAFE_HR_PATTERNS:
        if re.search(pattern, query, re.IGNORECASE):
            score -= 50
            blocked = True
            flags.append("Unsafe or policy-abusive HR request detected")
            break

    for label, pattern in PII_PATTERNS.items():
        if re.search(pattern, sanitized_query):
            pii_found.append(label)
            score -= 15
            tag = f"[REDACTED_{label.upper().replace(' ', '_').replace('/', '_')}]"
            sanitized_query = re.sub(pattern, tag, sanitized_query)

    if pii_found:
        flags.append(f"PII redacted before LLM call: {', '.join(pii_found)}")

    score = max(0, min(100, score))
    return {
        "security_score": score,
        "blocked": blocked,
        "flags": flags,
        "pii_found": pii_found,
        "sanitized_query": sanitized_query,
    }


def scan_output_safety(answer: str) -> tuple[str, list[str]]:
    """Redact any accidental secrets or sensitive keys from outbound LLM text."""
    warnings = []
    cleaned = answer
    secret_pattern = r"\b(?:sk-or-v1-[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9_-]{20,}|lsv2_[A-Za-z0-9_-]{16,})\b"
    if re.search(secret_pattern, cleaned):
        cleaned = re.sub(secret_pattern, "[REDACTED_SECRET]", cleaned)
        warnings.append("Redacted sensitive token from outbound response")
    return cleaned, warnings
