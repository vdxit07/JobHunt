# JobHunt — SDET Job Search Agent

A personal job-search automation agent that discovers relevant software testing
and SDET opportunities, filters them deterministically, uses an LLM to evaluate
candidate-job fit, and generates an application kit for the strongest matches.

The goal is to reduce the repetitive work involved in daily job hunting while
keeping the final application decision under the candidate's control.

> **Important:** This project finds, evaluates, and prepares applications.
> It does **not** automatically submit job applications.

---

## What It Does

The pipeline currently works in five stages:

```text
Job Boards
    ↓
Fetch Jobs
    ↓
Deterministic Filtering
    ↓
LLM Screening
    ↓
Experience / Seniority Validation
    ↓
Application Kit Generation
    ↓
HTML Digest + Tracker