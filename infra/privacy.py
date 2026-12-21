"""
Enterprise Privacy & PII/VIN Redaction Shield
Sanitizes sensitive customer identifiers (VINs, emails, phones, SSNs)
before data reaches LLMs, Web Search, Mem0, or LangSmith traces.
"""

import re
from typing import Any, Dict, List, Tuple

# ISO 3779 VIN candidate: 17 chars excluding I, O, Q
_VIN_PATTERN = re.compile(r"\b[A-HJ-NPR-Z0-9]{17}\b", re.IGNORECASE)
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}(?!\w)"
)
_SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

def _replace_vin(match: re.Match, detected: List[str]) -> str:
    """Replaces 17-char alphanumeric tokens only if they contain both letters and digits."""
    token = match.group(0)
    has_digit = any(ch.isdigit() for ch in token)
    has_alpha = any(ch.isalpha() for ch in token)
    if has_digit and has_alpha:
        if "VIN" not in detected:
            detected.append("VIN")
        return "[REDACTED_VIN]"
    return token

def redact_pii(text: str) -> Tuple[str, List[str]]:
    """
    Masks VINs, emails, phone numbers, and SSNs in a string.
    Returns (redacted_text, list_of_detected_pii_types).
    """
    if not text:
        return text, []

    detected: List[str] = []
    cleaned = text

    # 1. Emails
    if _EMAIL_PATTERN.search(cleaned):
        cleaned = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", cleaned)
        detected.append("EMAIL")

    # 2. SSNs (run before phone to avoid partial overlap)
    if _SSN_PATTERN.search(cleaned):
        cleaned = _SSN_PATTERN.sub("[REDACTED_SSN]", cleaned)
        detected.append("SSN")

    # 3. Phone Numbers
    if _PHONE_PATTERN.search(cleaned):
        cleaned = _PHONE_PATTERN.sub("[REDACTED_PHONE]", cleaned)
        detected.append("PHONE")

    # 4. 17-Char Vehicle Identification Numbers (VIN)
    cleaned = _VIN_PATTERN.sub(lambda m: _replace_vin(m, detected), cleaned)

    return cleaned, detected

def sanitize_diagnostic_inputs(
    vehicle_info: str,
    symptoms: str,
    technician_note: str = "",
) -> Dict[str, Any]:
    """
    Sanitizes all user-supplied diagnostic text fields together.
    """
    clean_vehicle, det_v = redact_pii(vehicle_info or "")
    clean_symptoms, det_s = redact_pii(symptoms or "")
    clean_note, det_n = redact_pii(technician_note or "")

    # Preserve order while deduplicating detected types
    all_detected = list(dict.fromkeys(det_v + det_s + det_n))

    return {
        "vehicle_info": clean_vehicle,
        "symptoms": clean_symptoms,
        "technician_note": clean_note,
        "pii_redacted_types": all_detected,
    }