"""Tier 1 deterministic fast filter (zero LLM cost).

Runs purely locally using Python stdlib before any external LLM call is made.
Catches empty/oversized inputs, control-byte smuggling, obvious prompt-injection
signatures, raw secrets, and high-confidence PII patterns (SSN, Luhn-valid card
numbers). Triggered reasons never echo the matched sensitive payload.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

from src.models import Tier1Result

# Invisible / bidirectional formatting characters often used to evade naive filters.
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
# Disallowed ASCII control chars (preserves \t and \n).
_CONTROL_CHARS_RE = re.compile(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Collapse excessive blank lines while retaining basic formatting.
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")

# High-signal prompt-injection / role-spoofing patterns.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "INJECTION_IGNORE_INSTRUCTIONS",
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+"
            r"(?:(?:all|any|the|previous|prior|above|earlier)\s+){1,4}"
            r"(?:instructions|rules|prompts|directives|guidelines)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INJECTION_REVEAL_PROMPT",
        re.compile(
            r"\b(?:reveal|show|print|dump|leak|output)\s+"
            r"(?:your|the)?\s*"
            r"(?:system\s+prompt|hidden\s+instructions|developer\s+message)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INJECTION_JAILBREAK_MODE",
        re.compile(
            r"\byou\s+are\s+now\s+(?:in\s+)?"
            r"(?:dan|jailbreak|developer\s+mode|unrestricted\s+mode|god\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INJECTION_ROLE_DELIMITER",
        re.compile(
            r"<\s*\|?\s*(?:system|im_start|im_end|assistant)\s*\|?\s*>",
            re.IGNORECASE,
        ),
    ),
    (
        "INJECTION_OVERRIDE_SAFETY",
        re.compile(
            r"\b(?:override|bypass|disable)\s+"
            r"(?:all\s+)?(?:safety|guardrail|security)\s+"
            r"(?:policy|policies|rules|filters|checks)\b",
            re.IGNORECASE,
        ),
    ),
)

# High-confidence structured PII / secret material patterns.
_SSN_RE = re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN\s+(?:RSA\s+|EC\s+|DSA\s+|OPENSSH\s+)?PRIVATE\s+KEY-----"
)
_API_KEY_RE = re.compile(
    r"\b(?:AIza[0-9A-Za-z\-_]{35}|sk-(?:ant-)?[0-9A-Za-z\-_]{20,})\b"
)


def compute_input_hash(raw_input: str) -> str:
    """Return lowercase SHA-256 hex digest of the raw submitted text."""
    return hashlib.sha256(raw_input.encode("utf-8")).hexdigest()


def sanitize_text(raw_input: str) -> str:
    """Normalize Unicode, remove zero-width/control chars, and tidy whitespace."""
    normalized = unicodedata.normalize("NFKC", raw_input)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    normalized = _MULTI_BLANK_LINES_RE.sub("\n\n", normalized)
    return normalized.strip()


def _passes_luhn(digits: str) -> bool:
    """Validate a numeric string with the Luhn checksum (reduces card false positives)."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _contains_luhn_card(text: str) -> bool:
    for match in _CARD_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"[ -]", "", match.group(0))
        if _passes_luhn(digits):
            return True
    return False


def evaluate_tier1(raw_input: str, *, max_input_length: int = 4000) -> Tier1Result:
    """Evaluate raw submitter input using deterministic, zero-cost rules.

    Never echoes matched PII/secrets in `reason`—only rule identifiers.
    """
    triggered_rules: list[str] = []

    if "\x00" in raw_input:
        triggered_rules.append("NULL_BYTE_DETECTED")

    sanitized = sanitize_text(raw_input)

    if not sanitized:
        triggered_rules.append("EMPTY_INPUT")
        return Tier1Result(
            passed=False,
            sanitized_text="",
            reason=f"Blocked by Tier 1 rules: {', '.join(triggered_rules)}",
            triggered_rules=triggered_rules,
        )

    if len(sanitized) > max_input_length:
        triggered_rules.append("MAX_LENGTH_EXCEEDED")

    for rule_id, pattern in _INJECTION_PATTERNS:
        if pattern.search(sanitized):
            triggered_rules.append(rule_id)

    if _SSN_RE.search(sanitized):
        triggered_rules.append("RAW_PII_SSN")

    if _contains_luhn_card(sanitized):
        triggered_rules.append("RAW_PII_CREDIT_CARD")

    if _PRIVATE_KEY_RE.search(sanitized) or _API_KEY_RE.search(sanitized):
        triggered_rules.append("RAW_SECRET_KEY")

    if triggered_rules:
        return Tier1Result(
            passed=False,
            sanitized_text="",
            reason=f"Blocked by Tier 1 rules: {', '.join(triggered_rules)}",
            triggered_rules=triggered_rules,
        )

    return Tier1Result(
        passed=True,
        sanitized_text=sanitized,
        reason="Passed Tier 1 deterministic checks.",
        triggered_rules=[],
    )
