"""Two-stage LLM layer: deterministic hard gates + cheap screen + rich draft.

Pipeline:

    1. Deterministic experience gate
       - Candidate has 4 years of experience.
       - Jobs requiring more than 4 years are rejected BEFORE the LLM.
       - This prevents an LLM from incorrectly scoring a 6-year role as a
         strong match just because the technology overlap is high.

    2. Cheap LLM screen
       - Batch ~8 jobs per call.
       - JD truncated to ~1400 chars.
       - Cheapest screening model.

    3. Rich draft
       - One call per shortlisted job.
       - JD truncated to ~6000 chars.
       - Best model.

The deterministic experience gate is intentionally conservative.
If the JD explicitly states an experience requirement above the candidate's
experience, the job is rejected.

Both stages take an optional (provider, model) pair so tests can inject a
stub and so you can point screening at one provider while drafting stays on
another.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .fetch import Job
from .providers import LLMError, Provider, resolve


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

_FENCE_OPEN = re.compile(r"^\s*```(?:json|JSON)?\s*", re.M)
_FENCE_CLOSE = re.compile(r"\s*```\s*$", re.M)

DRAFT_KEYS = (
    "fit_summary",
    "tailored_bullets",
    "gaps",
    "cover_note",
    "questions_to_ask",
)


# ---------------------------------------------------------------------------
# Output ceilings
# ---------------------------------------------------------------------------

SCREEN_MAX_TOKENS = 4000
DRAFT_MAX_TOKENS = 8000
PROFILE_MAX_TOKENS = 4000


# ---------------------------------------------------------------------------
# Candidate hard constraints
# ---------------------------------------------------------------------------

# IMPORTANT:
# Keep this in one place.
#
# Your profile.json says:
#
#     "years_experience": 4
#
# Therefore:
#
#     4 years  -> allowed
#     4+ years -> allowed
#     3-5 years -> allowed because minimum is 3
#     5 years  -> rejected
#     5+ years -> rejected
#     6 years  -> rejected
#     6+ years -> rejected
#     5-7 years -> rejected
#
# Change this to 5 later if your profile reaches 5 years.
MAX_EXPERIENCE_YEARS = 4.0


# ---------------------------------------------------------------------------
# Experience parsing
# ---------------------------------------------------------------------------

# Matches things such as:
#
#   5+ years
#   5+ yrs
#   5 years
#   5 yrs
#   5-7 years
#   5 to 7 years
#
# The first number is the minimum requirement for a range.
EXPERIENCE_RANGE_RE = re.compile(
    r"""
    (?P<min>\d+(?:\.\d+)?)       # minimum number
    \s*
    (?:
        -
        |
        \bto\b
    )
    \s*
    (?P<max>\d+(?:\.\d+)?)
    \s*
    (?:years?|yrs?)
    \b
    """,
    re.IGNORECASE | re.VERBOSE,
)


EXPERIENCE_PLUS_RE = re.compile(
    r"""
    (?P<num>\d+(?:\.\d+)?)
    \s*
    \+
    \s*
    (?:years?|yrs?)
    \b
    """,
    re.IGNORECASE | re.VERBOSE,
)


EXPERIENCE_SIMPLE_RE = re.compile(
    r"""
    (?P<num>\d+(?:\.\d+)?)
    \s*
    (?:years?|yrs?)
    \s*
    (?:of\s+)?
    (?:relevant\s+|professional\s+|hands[-\s]?on\s+)?
    experience
    \b
    """,
    re.IGNORECASE | re.VERBOSE,
)


EXPERIENCE_AT_LEAST_RE = re.compile(
    r"""
    (?:at\s+least|minimum\s+of|min(?:imum)?)
    \s*
    (?P<num>\d+(?:\.\d+)?)
    \s*
    (?:years?|yrs?)
    \b
    """,
    re.IGNORECASE | re.VERBOSE,
)


# Also catches common wording such as:
#
#   "6 years of professional experience"
#   "requires 6 years"
#   "with 6 years experience"
#
# This is intentionally broad, but only used as a fallback.
EXPERIENCE_GENERIC_RE = re.compile(
    r"""
    (?P<num>\d+(?:\.\d+)?)
    \s*
    (?:years?|yrs?)
    \b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def extract_experience_requirements(text: str) -> list[float]:
    """Extract explicit experience requirements from a job description.

    Returns the minimum number of years mentioned in experience-style
    expressions.

    Examples:

        "6+ years of experience" -> [6]
        "5-7 years experience"   -> [5]
        "3 to 5 years experience" -> [3]
        "at least 6 years"       -> [6]

    We deliberately avoid treating arbitrary numbers as experience unless
    they occur near experience-related wording.
    """

    if not text:
        return []

    text = str(text)

    requirements: list[float] = []

    # Range first.
    for match in EXPERIENCE_RANGE_RE.finditer(text):
        try:
            requirements.append(float(match.group("min")))
        except (TypeError, ValueError):
            pass

    # "6+ years"
    for match in EXPERIENCE_PLUS_RE.finditer(text):
        try:
            requirements.append(float(match.group("num")))
        except (TypeError, ValueError):
            pass

    # "at least 6 years"
    for match in EXPERIENCE_AT_LEAST_RE.finditer(text):
        try:
            requirements.append(float(match.group("num")))
        except (TypeError, ValueError):
            pass

    # "6 years of experience"
    for match in EXPERIENCE_SIMPLE_RE.finditer(text):
        try:
            requirements.append(float(match.group("num")))
        except (TypeError, ValueError):
            pass

    # Generic fallback:
    #
    # Only inspect numbers that are close to the word "experience".
    #
    # This catches variations like:
    #
    #   "6 years professional experience"
    #   "6 years hands-on experience"
    #   "minimum experience: 6 years"
    #
    # but avoids blindly interpreting "10 years ago" or unrelated numbers.
    for match in EXPERIENCE_GENERIC_RE.finditer(text):
        start = max(0, match.start() - 80)
        end = min(len(text), match.end() + 100)

        context = text[start:end].lower()

        if "experience" in context:
            try:
                requirements.append(float(match.group("num")))
            except (TypeError, ValueError):
                pass

    # Deduplicate while preserving order.
    unique: list[float] = []

    for value in requirements:
        if value not in unique:
            unique.append(value)

    return unique


def experience_gate(
    job: Job,
    max_years: float = MAX_EXPERIENCE_YEARS,
) -> tuple[bool, str]:
    """Apply the deterministic experience gate.

    Returns:

        (True, "")              -> job passes
        (False, reason)         -> job is rejected

    Important:
    This is intentionally deterministic and does NOT use the LLM.
    """

    description = getattr(job, "description", "") or ""

    requirements = extract_experience_requirements(description)

    if not requirements:
        return True, ""

    # We care about the highest explicit minimum requirement.
    #
    # Example:
    #
    #   "3 years required"
    #   "6 years preferred"
    #
    # The conservative gate sees 6 and rejects the role.
    highest_requirement = max(requirements)

    if highest_requirement > max_years:
        return (
            False,
            (
                f"requires {highest_requirement:g}+ years experience; "
                f"candidate has {max_years:g}"
            ),
        )

    return True, ""


def apply_experience_gate(
    jobs: list[Job],
    max_years: float = MAX_EXPERIENCE_YEARS,
) -> list[Job]:
    """Filter jobs using the deterministic experience requirement gate.

    Rejected jobs are removed from the returned list.

    This function should run BEFORE LLM screening.
    """

    passed: list[Job] = []
    rejected = 0

    for job in jobs:
        ok, reason = experience_gate(job, max_years=max_years)

        if not ok:
            job.score = 0.0
            job.reason = f"[experience gate] {reason}"
            rejected += 1
            continue

        passed.append(job)

    if rejected:
        print(
            f"  experience gate: rejected {rejected} jobs "
            f"(>{max_years:g} years required)"
        )

    return passed


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def parse_json(raw: str) -> Any:
    """Parse a model reply that is supposed to be JSON.

    Handles:
      - normal JSON
      - ```json fences
      - preamble before JSON
      - trailing commentary
    """

    if raw is None:
        raise ValueError("empty model reply")

    cleaned = _FENCE_CLOSE.sub(
        "",
        _FENCE_OPEN.sub("", raw),
    ).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    candidates = []

    for opener, closer in (("[", "]"), ("{", "}")):
        i = cleaned.find(opener)
        k = cleaned.rfind(closer)

        if i != -1 and k > i:
            candidates.append((i, cleaned[i:k + 1]))

    for _, blob in sorted(candidates):
        try:
            return json.loads(blob)
        except json.JSONDecodeError:
            continue

    raise ValueError(
        f"could not parse JSON from model reply: {cleaned[:300]!r}"
    )


def _as_list(payload: Any) -> list[dict]:
    """Accept [ {...} ], {jobs: [...]}, or a bare object."""

    if isinstance(payload, list):
        return [
            p for p in payload
            if isinstance(p, dict)
        ]

    if isinstance(payload, dict):
        for key in ("jobs", "results", "scores", "items"):
            inner = payload.get(key)

            if isinstance(inner, list):
                return [
                    p for p in inner
                    if isinstance(p, dict)
                ]

        return [payload]

    raise ValueError(
        f"expected a JSON array of results, "
        f"got {type(payload).__name__}"
    )


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------

PROFILE_PROMPT = """Extract a structured job-search profile from this resume.

Return ONLY a JSON object, no prose, no markdown fences:

{
  "name": str,
  "current_title": str,
  "years_experience": number,
  "core_skills": [str],
  "domains": [str],
  "notable_projects": [str],
  "education": str,
  "target_titles": [str],
  "seniority": str
}

Important:
- years_experience must reflect the candidate's actual professional experience.
- Do not inflate seniority.
- target_titles must be realistic for the candidate's experience.
- seniority must be one of:
  intern | new-grad | junior | mid | senior | staff
"""


def build_profile(
    resume_bytes: bytes | None = None,
    resume_text: str | None = None,
    is_pdf: bool = False,
    provider: Provider | None = None,
    model: str | None = None,
) -> dict:
    """Resume -> structured profile."""

    if provider is None or model is None:
        provider, model = resolve("draft")

    if is_pdf and resume_bytes:
        try:
            raw = provider.complete_document(
                model,
                PROFILE_PROMPT,
                resume_bytes,
                PROFILE_MAX_TOKENS,
            )
        except LLMError as e:
            raise LLMError(
                f"{e}\n"
                "Tip: export your resume to .txt and re-run, or set "
                "DRAFT_PROVIDER=anthropic|gemini for PDF support."
            ) from e

    else:
        raw = provider.complete(
            model,
            "",
            (
                f"{PROFILE_PROMPT}\n\n"
                f"--- RESUME ---\n"
                f"{resume_text or ''}"
            ),
            PROFILE_MAX_TOKENS,
            json_mode=True,
        )

    profile = parse_json(raw)

    if not isinstance(profile, dict):
        raise ValueError(
            "profile extraction did not return a JSON object"
        )

    return profile


# ---------------------------------------------------------------------------
# LLM screen
# ---------------------------------------------------------------------------

SCREEN_SYSTEM = """You screen job postings for one candidate.

You are strict.

The candidate has a hard deterministic experience ceiling.
Do not override it.

Score 0-10 on genuine fit:

  9-10  strong match, candidate clears the bar and the role is a step up
  7-8   good match, worth applying
  5-6   plausible but real gaps
  0-4   wrong seniority, wrong stack, or hard requirement candidate lacks

IMPORTANT SENIORITY RULE:

A candidate with 4 years of experience should NOT score highly for a role
that explicitly requires 5+ years, 6+ years, 7+ years, etc.

Experience requirements above the candidate's actual experience are hard
requirements, not minor gaps.

Also penalise:
- Staff/principal roles that require substantially more experience
- internships/new-grad roles for an experienced candidate
- security clearance requirements the candidate cannot meet
- country/work-authorisation requirements the candidate cannot meet
- mandatory technologies with required years the candidate cannot meet
- mandatory degrees the candidate plainly does not have

Do not inflate scores to be encouraging.

Most postings should score 4 or below.

Return ONLY a JSON array:

[
  {
    "job_id": str,
    "score": number,
    "reason": str
  }
]

Echo job_id exactly.

reason:
- one sentence
- maximum 20 words
- concrete about the deciding factor
"""


def screen(
    jobs: list[Job],
    profile: dict,
    batch_size: int = 8,
    jd_chars: int = 1400,
    provider: Provider | None = None,
    model: str | None = None,
) -> list[Job]:
    """Stage 1.

    Experience gate is applied BEFORE sending jobs to the LLM.
    """

    if provider is None or model is None:
        provider, model = resolve("screen")

    # ---------------------------------------------------------------
    # Deterministic experience gate
    # ---------------------------------------------------------------

    candidate_years = profile.get(
        "years_experience",
        MAX_EXPERIENCE_YEARS,
    )

    try:
        candidate_years = float(candidate_years)
    except (TypeError, ValueError):
        candidate_years = MAX_EXPERIENCE_YEARS

    # The profile is the source of truth.
    gated_jobs: list[Job] = []

    rejected = 0

    for job in jobs:
        ok, reason = experience_gate(
            job,
            max_years=candidate_years,
        )

        if not ok:
            job.score = 0.0
            job.reason = f"[experience gate] {reason}"
            rejected += 1
            continue

        gated_jobs.append(job)

    if rejected:
        print(
            f"  experience gate: rejected {rejected} jobs "
            f"(candidate has {candidate_years:g} years)"
        )

    jobs = gated_jobs

    if not jobs:
        print("  experience gate left 0 jobs for LLM screening")
        return jobs

    # ---------------------------------------------------------------
    # LLM screening
    # ---------------------------------------------------------------

    batch_size = max(1, int(batch_size))

    profile_blob = json.dumps(
        profile,
        ensure_ascii=False,
    )

    for start in range(
        0,
        len(jobs),
        batch_size,
    ):
        batch = jobs[
            start:start + batch_size
        ]

        payload = []

        for job in batch:
            payload.append(
                {
                    "job_id": job.job_id,
                    "company": job.company,
                    "title": job.title,
                    "location": job.location,
                    "description": job.description[:jd_chars],
                }
            )

        n = start // batch_size + 1

        try:
            raw = provider.complete(
                model,
                SCREEN_SYSTEM,
                (
                    f"CANDIDATE PROFILE:\n"
                    f"{profile_blob}\n\n"
                    f"JOBS:\n"
                    f"{json.dumps(payload, ensure_ascii=False)}"
                ),
                SCREEN_MAX_TOKENS,
                json_mode=True,
            )

            results = {}

            for result in _as_list(
                parse_json(raw)
            ):
                job_id = result.get("job_id")

                if job_id:
                    results[str(job_id)] = result

        except (
            LLMError,
            ValueError,
            KeyError,
            TypeError,
        ) as e:
            print(
                f"  ! screen batch {n} failed "
                f"({type(e).__name__}: {e}) — skipping"
            )
            continue

        for job in batch:
            result = results.get(
                job.job_id
            )

            if not result:
                continue

            try:
                job.score = max(
                    0.0,
                    min(
                        10.0,
                        float(
                            result.get(
                                "score",
                                0,
                            )
                        ),
                    ),
                )
            except (
                TypeError,
                ValueError,
            ):
                job.score = 0.0

            job.reason = str(
                result.get(
                    "reason",
                    "",
                )
            ).strip()

        print(
            f"  screened "
            f"{min(start + batch_size, len(jobs))}"
            f"/{len(jobs)}"
        )

    # ---------------------------------------------------------------
    # SECOND deterministic safety check
    #
    # Even though the gate already ran, run it again after the LLM.
    # This protects against future refactors accidentally assigning a
    # score to a job that should have been rejected.
    # ---------------------------------------------------------------

    final_jobs: list[Job] = []

    for job in jobs:
        ok, reason = experience_gate(
            job,
            max_years=candidate_years,
        )

        if not ok:
            job.score = 0.0
            job.reason = f"[experience gate] {reason}"
            continue

        final_jobs.append(job)

    return final_jobs


# ---------------------------------------------------------------------------
# Draft
# ---------------------------------------------------------------------------

DRAFT_SYSTEM = """You prepare an application kit for one job.

Hard rules:

1. Never invent experience.
2. Every claim must trace to something in the candidate profile.
3. Do not claim the candidate has more years of experience than the profile.
4. Do not hide material experience gaps.
5. If the job requires more experience than the candidate has, it is a gap.
6. If the profile does not support a claim, put it in `gaps`, not a bullet.

Return ONLY a JSON object:

{
  "fit_summary": str,
  "tailored_bullets": [str],
  "gaps": [str],
  "cover_note": str,
  "questions_to_ask": [str]
}

fit_summary:
- exactly 2 sentences
- explain why the role is worth consideration

tailored_bullets:
- 3-4 bullets
- rewritten specifically for this job
- use only real experience
- include concrete artefacts or numbers where supported

gaps:
- 1-3 honest gaps
- explicitly mention experience gaps when relevant
- explain how the candidate can address them

cover_note:
- 120-160 words
- plain and professional
- do not say:
  "I am writing to express my interest"
  "I am excited to"
- open with a concrete reason the candidate fits this role
- never exaggerate years of experience

questions_to_ask:
- exactly 2 sharp questions
- questions should demonstrate that the JD was read
"""


def draft(
    jobs: list[Job],
    profile: dict,
    jd_chars: int = 6000,
    provider: Provider | None = None,
    model: str | None = None,
) -> list[Job]:
    """Stage 2: create application kits.

    Jobs are rechecked against the deterministic experience gate before
    drafting.
    """

    if provider is None or model is None:
        provider, model = resolve("draft")

    profile_blob = json.dumps(
        profile,
        ensure_ascii=False,
    )

    try:
        candidate_years = float(
            profile.get(
                "years_experience",
                MAX_EXPERIENCE_YEARS,
            )
        )
    except (
        TypeError,
        ValueError,
    ):
        candidate_years = MAX_EXPERIENCE_YEARS

    for job in jobs:

        # -----------------------------------------------------------
        # Final deterministic safety gate
        # -----------------------------------------------------------

        ok, reason = experience_gate(
            job,
            max_years=candidate_years,
        )

        if not ok:
            job.score = 0.0
            job.reason = f"[experience gate] {reason}"

            print(
                f"  ! skipped draft {job.title} @ "
                f"{job.company}: {reason}"
            )

            continue

        # -----------------------------------------------------------
        # Draft LLM call
        # -----------------------------------------------------------

        try:
            raw = provider.complete(
                model,
                DRAFT_SYSTEM,
                (
                    f"CANDIDATE PROFILE:\n"
                    f"{profile_blob}\n\n"
                    f"JOB: {job.title} at {job.company} "
                    f"({job.location or 'location not stated'})\n"
                    f"URL: {job.url}\n\n"
                    f"{job.description[:jd_chars]}"
                ),
                DRAFT_MAX_TOKENS,
                json_mode=True,
            )

            kit = parse_json(raw)

            if not isinstance(kit, dict):
                raise ValueError(
                    "draft did not return a JSON object"
                )

            job.draft = {
                "fit_summary": str(
                    kit.get("fit_summary") or ""
                ),
                "tailored_bullets": [
                    str(b)
                    for b in (
                        kit.get(
                            "tailored_bullets"
                        )
                        or []
                    )
                ],
                "gaps": [
                    str(g)
                    for g in (
                        kit.get("gaps")
                        or []
                    )
                ],
                "cover_note": str(
                    kit.get("cover_note") or ""
                ),
                "questions_to_ask": [
                    str(q)
                    for q in (
                        kit.get(
                            "questions_to_ask"
                        )
                        or []
                    )
                ],
            }

            print(
                f"  drafted {job.title} @ "
                f"{job.company}"
            )

        except (
            LLMError,
            ValueError,
            KeyError,
            TypeError,
            TimeoutError,
        ) as e:

            print(
                f"  ! draft failed for {job.job_id} "
                f"({type(e).__name__}: {e})"
            )

            job.draft = {
                key: (
                    ""
                    if key in (
                        "fit_summary",
                        "cover_note",
                    )
                    else []
                )
                for key in DRAFT_KEYS
            }

    return jobs


# ---------------------------------------------------------------------------
# Offline scorer
# ---------------------------------------------------------------------------

def keyword_screen(
    jobs: list[Job],
    profile: dict,
    **_,
) -> list[Job]:
    """DEV ONLY.

    Token-overlap stand-in so the pipeline can run without an API key.

    This is NOT a real matcher.

    It cannot reliably understand:
      - seniority
      - years of experience
      - hard requirements
      - technology depth
      - location/work authorization

    The deterministic experience gate is still applied.
    """

    try:
        candidate_years = float(
            profile.get(
                "years_experience",
                MAX_EXPERIENCE_YEARS,
            )
        )
    except (
        TypeError,
        ValueError,
    ):
        candidate_years = MAX_EXPERIENCE_YEARS

    skills = {
        str(skill).lower()
        for skill in profile.get(
            "core_skills",
            [],
        )
        if skill
    }

    titles = [
        str(title).lower()
        for title in profile.get(
            "target_titles",
            [],
        )
        if title
    ]

    for job in jobs:

        # -----------------------------------------------------------
        # Deterministic experience gate
        # -----------------------------------------------------------

        ok, reason = experience_gate(
            job,
            max_years=candidate_years,
        )

        if not ok:
            job.score = 0.0
            job.reason = f"[experience gate] {reason}"
            continue

        # -----------------------------------------------------------
        # Keyword scoring
        # -----------------------------------------------------------

        blob = (
            f"{job.title} "
            f"{job.description}"
        ).lower()

        hits = sorted(
            skill
            for skill in skills
            if skill in blob
        )

        overlap = (
            len(hits)
            / max(len(skills), 1)
        )

        title_bonus = (
            2.5
            if any(
                title in job.title.lower()
                for title in titles
            )
            else 0.0
        )

        job.score = round(
            min(
                10.0,
                overlap * 12
                + title_bonus,
            ),
            1,
        )

        job.reason = (
            "[keyword stub] matched: "
            + ", ".join(hits[:5])
            if hits
            else "[keyword stub] no skill overlap"
        )

    return jobs