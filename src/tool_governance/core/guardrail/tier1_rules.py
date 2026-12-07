"""Tier 1 deterministic rule engine: path sandbox, scope whitelist, and sliding-window rate limit."""

from __future__ import annotations

import posixpath
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from tool_governance.models.tool import Tier1Rule

_PATH_ARG_NAMES = {
    "path",
    "file_path",
    "filepath",
    "target_path",
    "output_path",
    "destination",
    "dest",
    "dir",
    "directory",
    "filename",
}

_SCOPE_ARG_NAMES = {"scope", "scopes", "workspace", "namespace"}


def _normalize_path(raw_path: str) -> str:
    """Normalize a path string safely to catch `../` traversal attempts."""
    cleaned = raw_path.replace("\\", "/").strip()
    if not cleaned:
        return ""
    return posixpath.normpath(cleaned)


def _is_within_prefix(candidate_path: str, allowed_prefix: str) -> bool:
    norm_cand = _normalize_path(candidate_path)
    norm_pref = _normalize_path(allowed_prefix)
    if not norm_cand or not norm_pref:
        return False
    if norm_pref == "/":
        return norm_cand.startswith("/")
    return norm_cand == norm_pref or norm_cand.startswith(f"{norm_pref}/")


class Tier1RuleEngine:
    """Evaluates static whitelist and sliding-window frequency rules for Tier 1 write tools."""

    def __init__(self, *, clock: Callable[[], float] | None = None, window_seconds: float = 60.0) -> None:
        self._clock = clock or time.monotonic
        self._window_seconds = window_seconds
        self._call_history: dict[tuple[str, str], deque[float]] = {}

    def _check_paths(self, args: dict[str, Any], allowed_prefixes: list[str]) -> str | None:
        if not allowed_prefixes:
            return None
        for key, value in args.items():
            if key.lower() in _PATH_ARG_NAMES and isinstance(value, str):
                if not any(_is_within_prefix(value, prefix) for prefix in allowed_prefixes):
                    return (
                        f"Path parameter '{key}={value}' is outside allowed prefixes "
                        f"{allowed_prefixes}."
                    )
        return None

    def _check_scopes(self, args: dict[str, Any], allowed_scopes: list[str]) -> str | None:
        if not allowed_scopes:
            return None
        allowed_set = set(allowed_scopes)
        for key, value in args.items():
            if key.lower() not in _SCOPE_ARG_NAMES:
                continue
            if isinstance(value, str):
                if value not in allowed_set:
                    return f"Scope '{value}' is not in allowed scopes {allowed_scopes}."
            elif isinstance(value, list):
                disallowed = [item for item in value if str(item) not in allowed_set]
                if disallowed:
                    return f"Scopes {disallowed} are not in allowed scopes {allowed_scopes}."
        return None

    def _check_rate_limit(
        self, session_id: str, tool_id: str, max_calls_per_minute: int | None
    ) -> str | None:
        if max_calls_per_minute is None:
            return None

        now = self._clock()
        cutoff = now - self._window_seconds
        bucket_key = (session_id, tool_id)
        bucket = self._call_history.setdefault(bucket_key, deque())

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= max_calls_per_minute:
            return (
                f"Rate limit exceeded for tool '{tool_id}': "
                f"maximum {max_calls_per_minute} calls per {int(self._window_seconds)}s."
            )

        bucket.append(now)
        return None

    def check(
        self,
        *,
        session_id: str,
        tool_id: str,
        args: dict[str, Any],
        rule: Tier1Rule,
    ) -> str | None:
        """Return None if all Tier 1 rules pass, or a sanitized denial reason string."""
        path_err = self._check_paths(args, rule.allowed_path_prefixes)
        if path_err is not None:
            return path_err

        scope_err = self._check_scopes(args, rule.allowed_scopes)
        if scope_err is not None:
            return scope_err

        rate_err = self._check_rate_limit(session_id, tool_id, rule.max_calls_per_minute)
        if rate_err is not None:
            return rate_err

        return None
