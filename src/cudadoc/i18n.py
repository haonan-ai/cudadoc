"""Bilingual EN/ZH language detection helper."""

from __future__ import annotations

import os


def detect_default_lang(explicit: str | None = None) -> str:
    if explicit in ("en", "zh"):
        return explicit
    for k in ("LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"):
        if os.environ.get(k, "").lower().startswith("zh"):
            return "zh"
    return "en"


def pick(lang: str, en: str, zh: str) -> str:
    return zh if lang == "zh" else en
