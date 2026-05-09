import re, hashlib
from pathlib import Path
from typing import Dict
from .canonical import CanonicalResume
from .llm import OllamaLLM

def sanitize(text: str) -> str:
    text = re.sub(r"\b(I|me|my|we|our|us)\b", "", text, flags=re.I)
    text = text.replace("—", "-")
    text = re.sub(r"\b(very|highly|extremely|passionate|dynamic)\b", "", text, flags=re.I)
    text = re.sub(r"[\U0001F300-\U0001FAFF]", "", text)
    return text.strip()

def job_version(job_id: str, title: str, company: str) -> str:
    return hashlib.sha1(f"{job_id}{title}{company}".encode()).hexdigest()[:8]

class ResumeGenerator:
    def __init__(self, canonical: CanonicalResume, llm: OllamaLLM, resumes_dir: Path):
        self.canonical = canonical
        self.llm = llm
        self.resumes_dir = resumes_dir
        self.resumes_dir.mkdir(parents=True, exist_ok=True)

    def build_prompt(self, job: Dict) -> str:
        jd = job["description"]
        exp = self.canonical.filter_experience(jd)
        proj = self.canonical.filter_projects(jd)
        skills = self.canonical.filter_skills(jd)

        def fmt_role(r: Dict) -> str:
            bullets = "\n  " + "\n  ".join(r.get("bullets", [])) if r.get("bullets") else ""
            return f"* {r.get('role','')} - {r.get('organization','')}\n{bullets}".strip()

        def fmt_proj(p: Dict) -> str:
            lines = "\n  " + "\n  ".join(p.get("description", [])) if p.get("description") else ""
            return f"* {p.get('name','')}\n{lines}".strip()

        contact = self.canonical.data.get("contact", {})
        summary = " ".join((self.canonical.data.get("summary", []) or [])[:2])
        education = self.canonical.data.get("education", []) or []
        certs = self.canonical.data.get("certifications", []) or []

        return f"""CONTACT:
{contact.get('name','')} | {contact.get('location','')}
{contact.get('email','')} | {contact.get('linkedin','')} | {contact.get('github','')}

TARGET ROLE:
{job['title']} - {job['company']}

JOB DESCRIPTION:
{jd}

CANONICAL SUMMARY:
{summary}

SELECTED CORE SKILLS:
{", ".join(skills)}

SELECTED EXPERIENCE:
{chr(10).join(fmt_role(r) for r in exp) if exp else "(no matching roles found)"}

SELECTED PROJECTS:
{chr(10).join(fmt_proj(p) for p in proj) if proj else "(no matching projects found)"}

EDUCATION:
{chr(10).join(f"* {e.get('degree','')}, {e.get('institution','')}" for e in education) if education else "(none)"}

CERTIFICATIONS:
{chr(10).join(f"* {c.get('name','')} - {c.get('issuer','')}" for c in certs) if certs else "(none)"}

FORMAT RULES:
- Plain text only
- No first-person pronouns
- No emojis
- No filler adjectives
- No em dashes (use hyphen)
- Maximum two pages
- Sections in this exact order:
  Professional Summary
  Core Skills
  Professional Experience
  Projects (optional)
  Education
  Certifications
"""

    def generate_text_resume(self, job: Dict) -> Path:
        v = job_version(job["job_id"], job["title"], job["company"])
        safe_company = re.sub(r"[^a-zA-Z0-9]+", "_", job["company"]).strip("_")[:40]
        safe_title = re.sub(r"[^a-zA-Z0-9]+", "_", job["title"]).strip("_")[:40]
        out = self.resumes_dir / f"{safe_company}_{safe_title}_v{v}.txt"

        system = ("You are an ATS resume formatter. Do not invent content. "
                  "Use only the provided canonical data. "
                  "Enforce: no first person, no emojis, no filler adjectives, no em dashes, max two pages.")
        text = sanitize(self.llm.generate(self.build_prompt(job), system))
        out.write_text(text)
        return out

class CoverLetterGenerator:
    def __init__(self, canonical: CanonicalResume, llm: OllamaLLM, out_dir: Path):
        self.canonical = canonical
        self.llm = llm
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def generate(self, job: Dict) -> Path:
        v = job_version(job["job_id"], job["title"], job["company"])
        safe_company = re.sub(r"[^a-zA-Z0-9]+", "_", job["company"]).strip("_")[:40]
        safe_title = re.sub(r"[^a-zA-Z0-9]+", "_", job["title"]).strip("_")[:40]
        out = self.out_dir / f"{safe_company}_{safe_title}_v{v}_cover.txt"

        jd = job["description"]
        exp = self.canonical.filter_experience(jd)
        proj = self.canonical.filter_projects(jd)
        contact = self.canonical.data.get("contact", {})
        summary = " ".join((self.canonical.data.get("summary", []) or [])[:2])

        bullets = []
        for r in exp[:2]:
            bullets.extend((r.get("bullets", []) or [])[:3])
        bullets = bullets[:5]

        proj_lines = []
        for p in proj[:2]:
            proj_lines.extend((p.get("description", []) or [])[:2])
        proj_lines = proj_lines[:4]

        system = ("You are a cover letter formatter. Do not invent facts. "
                  "No first person, no emojis, no filler adjectives, no em dashes. "
                  "Plain text. Maximum 3 short paragraphs.")
        prompt = f"""CONTACT:
{contact.get('name','')} | {contact.get('email','')} | {contact.get('linkedin','')}

JOB:
{job['title']} - {job['company']}

JOB DESCRIPTION:
{jd}

CANONICAL SUMMARY:
{summary}

RELEVANT EXPERIENCE BULLETS:
- """ + "\n- ".join(bullets) + f"""

RELEVANT PROJECT NOTES:
- """ + "\n- ".join(proj_lines) + f"""

INSTRUCTIONS:
Write 3 paragraphs:
1) Fit for the role and alignment to requirements (no first person)
2) Evidence from bullets/projects (no new claims)
3) Close with availability and appreciation (no first person)
"""
        text = sanitize(self.llm.generate(prompt, system, temperature=0.2, num_predict=700))
        out.write_text(text)
        return out
