#!/usr/bin/env python3
"""
AI-OS Job Automation System (WSL2 Optimized)
Canonical ATS Pipeline Integrated (1-and-done patch)

- Removes LLM-authored resume/cover logic
- Delegates resume + cover generation to ai-job CLI
- Adds ATS decision gate (LOW / MEDIUM / HIGH)
- Preserves scraping, RAG scoring, tracking
"""

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional
import requests
from dataclasses import dataclass, asdict

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
APPLICATIONS_DIR = DATA_DIR / "applications"
RESUMES_DIR = DATA_DIR / "resumes"
COVER_LETTERS_DIR = DATA_DIR / "cover-letters"
LOGS_DIR = DATA_DIR / "logs"

RAG_URL = "http://localhost:9101"
OLLAMA_URL = "http://localhost:11435"

@dataclass
class Job:
    job_id: str
    title: str
    company: str
    location: str
    description: str
    url: str
    salary: Optional[str] = None
    source: str = "indeed"
    posted_date: Optional[str] = None
    match_score: float = 0.0

    def to_dict(self):
        return asdict(self)

@dataclass
class Application:
    job_id: str
    job_title: str
    company: str
    applied_date: str
    resume_version: str
    cover_letter_path: Optional[str] = None
    status: str = "submitted"
    notes: str = ""

    def to_dict(self):
        return asdict(self)

class RAGMemory:
    def __init__(self, base_url: str = RAG_URL):
        self.base_url = base_url

    def search(self, query: str, limit: int = 5) -> List[Dict]:
        try:
            r = requests.post(f"{self.base_url}/search", json={"query": query, "limit": limit}, timeout=30)
            r.raise_for_status()
            return r.json()["results"]
        except Exception:
            return []

    def get_relevant_experience(self, job_description: str, limit: int = 5) -> str:
        results = self.search(job_description, limit=limit)
        return "\n\n".join([r["text"] for r in results if r.get("score", 0) > 0.25])

class OllamaLLM:
    def __init__(self, model: str = "qwen2.5-coder:7b"):
        self.model = model
        self.url = OLLAMA_URL

    def generate(self, prompt: str) -> str:
        try:
            payload = {"model": self.model, "prompt": prompt, "stream": False}
            r = requests.post(f"{self.url}/api/generate", json=payload, timeout=120)
            r.raise_for_status()
            return r.json()["response"]
        except Exception:
            return ""

class JobMatcher:
    def __init__(self, rag: RAGMemory, llm: OllamaLLM):
        self.rag = rag
        self.llm = llm

    def score_job(self, job: Job) -> float:
        exp = self.rag.get_relevant_experience(job.description, limit=3)
        if not exp:
            return 0.0
        resp = self.llm.generate(f"Score 0-1: {exp[:400]}")
        import re
        nums = re.findall(r"0\.\d+|1\.0|0", resp)
        return float(nums[0]) if nums else 0.5

class ApplicationTracker:
    def __init__(self, path: Path):
        self.path = path
        self.apps = self._load()

    def _load(self):
        if self.path.exists():
            try:
                return [Application(**a) for a in json.loads(self.path.read_text())]
            except Exception:
                pass
        return []

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps([a.to_dict() for a in self.apps], indent=2))

    def has_applied(self, job_id: str) -> bool:
        return any(a.job_id == job_id for a in self.apps)

    def add(self, app: Application):
        self.apps.append(app)
        self._save()

class JobAutomationSystem:
    def __init__(self):
        self.rag = RAGMemory()
        self.llm = OllamaLLM()
        self.matcher = JobMatcher(self.rag, self.llm)
        self.tracker = ApplicationTracker(APPLICATIONS_DIR / "applications.json")
        for d in [APPLICATIONS_DIR, RESUMES_DIR, COVER_LETTERS_DIR, LOGS_DIR]:
            d.mkdir(parents=True, exist_ok=True)

    def process_job(self, job: Job, min_score: float = 0.6) -> Dict:
        result = {"job_id": job.job_id, "title": job.title, "company": job.company, "action": "skipped"}

        if self.tracker.has_applied(job.job_id):
            result["reason"] = "Already applied"
            return result

        score = self.matcher.score_job(job)
        job.match_score = score
        result["score"] = score

        if score < min_score:
            result["reason"] = "Score below threshold"
            return result

        job_json = DATA_DIR / f"{job.job_id}.json"
        job_json.write_text(json.dumps(job.to_dict(), indent=2))

        subprocess.run(["ai-job", "decide", str(job_json)], check=True)

        decision = json.loads((DATA_DIR / "decisions" / f"{job.job_id}_decision.json").read_text())
        if decision["action"] == "SKIP":
            result["reason"] = decision["reason"]
            return result

        subprocess.run(["ai-job", "generate", str(job_json)], check=True)

        resume_txt = sorted(RESUMES_DIR.glob("*.txt"), key=lambda p: p.stat().st_mtime)[-1]
        subprocess.run(["ai-job", "render", str(resume_txt)], check=True)

        app = Application(
            job_id=job.job_id,
            job_title=job.title,
            company=job.company,
            applied_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            resume_version=resume_txt.name,
            status="generated",
        )
        self.tracker.add(app)

        result["action"] = "generated"
        result["resume"] = str(resume_txt)
        return result
