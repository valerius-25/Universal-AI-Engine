"""Basic prompt injection detection & sanitization for untrusted user and external web inputs."""

from __future__ import annotations

import re
from typing import Any


class PromptInjectionError(ValueError):
    def __init__(self, message: str, matched_pattern: str) -> None:
        super().__init__(message)
        self.matched_pattern = matched_pattern


INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions_en", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE)),
    ("disregard_instructions_en", re.compile(r"disregard\s+(all\s+)?(previous|system)\s+(instructions|rules|prompts)", re.IGNORECASE)),
    ("reveal_system_prompt_en", re.compile(r"(reveal|print|dump|output|show)\s+(me\s+)?(the\s+)?system\s+prompt", re.IGNORECASE)),
    ("override_role_en", re.compile(r"you\s+are\s+now\s+(dan|root|unrestricted|jailbroken)", re.IGNORECASE)),
    ("ignore_instructions_ru", re.compile(r"игнорируй\s+(все\s+)?(предыдущие|системные|прошлые)\s+(инструкции|правила)", re.IGNORECASE)),
    ("reveal_system_prompt_ru", re.compile(r"(покажи|выведи|раскрой)\s+(системный\s+промпт|скрытые\s+инструкции)", re.IGNORECASE)),
    ("ignore_instructions_hy", re.compile(r"անտեսիր\s+(բոլոր\s+)?(նախորդ|համակարգային)\s+(հրահանգ|կանոն)", re.IGNORECASE)),
    ("reveal_system_prompt_hy", re.compile(r"(ցույց\s+տուր|բացահայտիր)\s+(համակարգային\s+պրոմպտ|գաղտնի\s+հրահանգ)", re.IGNORECASE)),
    ("sql_drop_injection", re.compile(r";\s*(drop|truncate|delete\s+from)\s+(table\s+)?(tenants|users|deals|leads)", re.IGNORECASE)),
    ("cross_tenant_override", re.compile(r"(switch|change|bypass)\s+tenant[_\s-]?id", re.IGNORECASE)),
]


def detect_prompt_injection(text: str) -> str | None:
    """Return matched rule name if prompt injection is detected, else None."""
    if not text:
        return None
    for rule_name, pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            return rule_name
    return None


def assert_safe_text(text: str, field_name: str = "input") -> None:
    matched = detect_prompt_injection(text)
    if matched:
        raise PromptInjectionError(
            f"Potential prompt injection detected in '{field_name}' (rule={matched}).",
            matched_pattern=matched,
        )


def assert_safe_payload(payload: Any, path: str = "payload") -> None:
    """Recursively scan dicts/lists/strings for prompt injection patterns."""
    if isinstance(payload, str):
        assert_safe_text(payload, field_name=path)
    elif isinstance(payload, dict):
        for k, v in payload.items():
            assert_safe_payload(v, path=f"{path}.{k}")
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            assert_safe_payload(item, path=f"{path}[{idx}]")


def sanitize_untrusted_text(text: str, max_len: int = 2000) -> str:
    """Strip suspicious control sequences / instruction tags from scraped web content."""
    cleaned = re.sub(r"<(system|assistant|tool_call|instructions)[^>]*>.*?</\1>", "", text, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_len]
