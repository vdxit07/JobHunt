from __future__ import annotations

import time
from pathlib import Path

import requests
import yaml


TIMEOUT = 15

HEADERS = {
    "User-Agent": "jobhunt-company-verifier/1.0"
}

ENDPOINTS = {
    "greenhouse": (
        "https://boards-api.greenhouse.io/v1/boards/"
        "{slug}/jobs?content=true"
    ),
    "lever": (
        "https://api.lever.co/v0/postings/"
        "{slug}?mode=json"
    ),
    "ashby": (
        "https://api.ashbyhq.com/posting-api/job-board/"
        "{slug}?includeCompensation=true"
    ),
}


QA_TERMS = (
    "sdet",
    "software development engineer in test",
    "software engineer in test",
    "test engineer",
    "test automation",
    "qa engineer",
    "quality engineer",
    "quality assurance",
    "automation engineer",
)


def fetch(url: str):
    try:
        response = requests.get(
            url,
            headers=HEADERS,
            timeout=TIMEOUT,
        )

        if response.status_code != 200:
            return None

        return response.json()

    except Exception:
        return None


def extract_jobs(ats: str, data):
    if ats == "greenhouse":
        if isinstance(data, dict):
            return data.get("jobs") or []

    elif ats == "lever":
        if isinstance(data, list):
            return data

    elif ats == "ashby":
        if isinstance(data, dict):
            return data.get("jobs") or []

    return []


def is_qa_job(job: dict) -> bool:
    title = (
        job.get("title")
        or job.get("text")
        or ""
    ).lower()

    return any(term in title for term in QA_TERMS)


def verify_company(company: dict):
    name = company["name"]
    slug = company["slug"]

    print(f"\n{name}")

    for ats, template in ENDPOINTS.items():
        url = template.format(slug=slug)

        data = fetch(url)

        if data is None:
            print(f"  - {ats:<12} failed")
            continue

        jobs = extract_jobs(ats, data)

        if not jobs:
            print(f"  - {ats:<12} valid, 0 jobs")
            continue

        qa_jobs = sum(
            1 for job in jobs
            if is_qa_job(job)
        )

        print(
            f"  ✓ {ats:<12} "
            f"{len(jobs):>4} jobs "
            f"({qa_jobs} QA/SDET)"
        )

        return {
            "ats": ats,
            "slug": slug,
            "name": name,
            "job_count": len(jobs),
            "qa_job_count": qa_jobs,
        }

    print("  ✗ no supported ATS found")
    return None


def main():
    root = Path(__file__).resolve().parent.parent

    input_file = root / "candidate_companies.yaml"
    output_file = root / "companies_verified.yaml"
    report_file = root / "company_verification_report.yaml"

    with input_file.open(
        "r",
        encoding="utf-8",
    ) as f:
        data = yaml.safe_load(f) or {}

    candidates = data.get("companies") or []

    verified = []
    failed = []

    print("=" * 60)
    print("JOBHUNT COMPANY / ATS VERIFIER")
    print("=" * 60)
    print(f"Candidates: {len(candidates)}")

    for company in candidates:
        result = verify_company(company)

        if result:
            verified.append(result)
        else:
            failed.append(company)

        time.sleep(0.25)

    # Production-ready companies.yaml
    production = {
        "companies": [
            {
                "ats": item["ats"],
                "slug": item["slug"],
                "name": item["name"],
            }
            for item in verified
        ]
    }

    with output_file.open(
        "w",
        encoding="utf-8",
    ) as f:
        yaml.safe_dump(
            production,
            f,
            sort_keys=False,
            allow_unicode=True,
        )

    report = {
        "verified": verified,
        "failed": failed,
    }

    with report_file.open(
        "w",
        encoding="utf-8",
    ) as f:
        yaml.safe_dump(
            report,
            f,
            sort_keys=False,
            allow_unicode=True,
        )

    print("\n" + "=" * 60)
    print("RESULT")
    print("=" * 60)
    print(f"Candidates : {len(candidates)}")
    print(f"Verified   : {len(verified)}")
    print(f"Failed     : {len(failed)}")
    print()
    print(f"Created: {output_file}")
    print(f"Created: {report_file}")


if __name__ == "__main__":
    main()