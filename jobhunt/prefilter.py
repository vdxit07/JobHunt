"""Deterministic filter that runs BEFORE any LLM call."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from .fetch import Job


REMOTE_HINTS = (
    "remote",
    "anywhere",
    "work from home",
    "wfh",
    "distributed",
)

# Cheap JD signals that indicate QA/SDET/automation relevance.
JD_SIGNALS = (
    "selenium",
    "rest assured",
    "testng",
    "junit",
    "cucumber",
    "webdriver",
    "automation framework",
    "automated testing",
    "automated test",
    "test automation",
    "qa automation",
    "quality assurance",
    "software testing",
    "api testing",
    "api automation",
    "performance testing",
    "regression testing",
    "integration testing",
    "end to end testing",
    "e2e testing",
    "test engineer",
    "sdet",
    "quality engineer",
    "test framework",
)


def _any_match(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text, re.I) for p in patterns)


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None

    v = value.replace("Z", "+00:00")

    for fmt in (None, "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = (
                datetime.fromisoformat(v)
                if fmt is None
                else datetime.strptime(v, fmt)
            )
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue

    return None


def _jd_has_signal(description: str) -> bool:
    """Cheap keyword check against the job description."""
    text = (description or "").lower()

    return any(signal in text for signal in JD_SIGNALS)


def prefilter(jobs: list[Job], cfg: dict) -> list[Job]:
    inc = cfg.get("include_titles") or [r"."]
    exc = cfg.get("exclude_titles") or []

    locs = [l.lower() for l in (cfg.get("locations") or [])]

    allow_remote = bool(cfg.get("allow_remote", True))

    max_age = cfg.get("max_age_days")

    cutoff = (
        datetime.now(timezone.utc) - timedelta(days=max_age)
        if max_age
        else None
    )

    kept = []

    stats = {
        "title": 0,
        "location": 0,
        "age": 0,
    }

    for j in jobs:

        # ---------------------------------------------------------
        # TITLE / JD RELEVANCE
        # ---------------------------------------------------------
        #
        # A job passes if:
        #
        #   1. The title directly matches our QA/SDET patterns
        #
        # OR
        #
        #   2. The title is a Software Engineer role AND the JD
        #      contains QA/testing/automation signals.
        #
        # This allows:
        #
        #   Software Engineer
        #   -> JD contains Selenium + REST Assured
        #
        # to reach the LLM.
        # ---------------------------------------------------------

        title_match = _any_match(inc, j.title)

        software_engineer_title = re.search(
            r"\bsoftware\s+engineer\b",
            j.title,
            re.I,
        )

        jd_match = _jd_has_signal(j.description)

        relevant = title_match or (
            software_engineer_title is not None and jd_match
        )

        # Exclusions ALWAYS win.
        if relevant and exc and _any_match(exc, j.title):
            relevant = False

        if not relevant:
            stats["title"] += 1
            continue

        # ---------------------------------------------------------
        # LOCATION
        # ---------------------------------------------------------

        if locs:
            hay = f"{j.location} {j.title}".lower()

            is_remote = (
                allow_remote
                and any(h in hay for h in REMOTE_HINTS)
            )

            if not is_remote and not any(l in hay for l in locs):
                stats["location"] += 1
                continue

        # ---------------------------------------------------------
        # AGE
        # ---------------------------------------------------------

        if cutoff:
            posted = _parse_date(j.posted_at)

            if posted and posted < cutoff:
                stats["age"] += 1
                continue

        kept.append(j)

    print(
        f"  prefilter: {len(jobs)} -> {len(kept)} "
        f"(dropped title={stats['title']} "
        f"location={stats['location']} "
        f"stale={stats['age']})"
    )

    return kept