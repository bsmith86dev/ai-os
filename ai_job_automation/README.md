# AI Job Automation Toolkit (Canonical Resume + ATS Pipeline)

This toolkit makes resume/cover letter generation deterministic and ATS-safe by locking a canonical resume JSON as the single source of truth.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

## Edit your truth source
- `canonical_resume.json`

## Try the sample job
```bash
ai-job decide sample_job.json
ai-job generate sample_job.json
ai-job weekly
ai-job recommend
```

## Render PDF/DOCX
```bash
ai-job render data/resumes/ExampleCo_Incident_Response_Analyst_vXXXXXXXX.txt
```

## Auto-apply (optional)
Browser automation can violate job board terms. If you use it, comply with site rules.
A generic Playwright step-runner is provided in `ai_job_automation/auto_apply_playwright.py`.
Install extra deps:
```bash
pip install -r requirements-extra-playwright.txt
playwright install
```
