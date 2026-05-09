import json
from pathlib import Path
import typer

from .canonical import CanonicalResume, ATSScorer
from .llm import OllamaLLM
from .resume import ResumeGenerator, CoverLetterGenerator
from .render import ResumeRenderer
from .gate import SubmissionGate
from .review_ui import prompt_human_review
from .analytics import weekly_summary, tuning_recommendations

app = typer.Typer(add_completion=False)

def ensure_dirs(base: Path):
    (base / "data" / "resumes").mkdir(parents=True, exist_ok=True)
    (base / "data" / "cover-letters").mkdir(parents=True, exist_ok=True)
    (base / "data" / "ats-reports").mkdir(parents=True, exist_ok=True)
    (base / "data" / "decisions").mkdir(parents=True, exist_ok=True)
    (base / "data" / "rendered").mkdir(parents=True, exist_ok=True)

def load_job(path: Path) -> dict:
    return json.loads(path.read_text())

@app.command()
def decide(job_json: Path = typer.Argument(..., exists=True),
           canonical_json: Path = typer.Option(Path("canonical_resume.json"))):
    """Create ATS report + decision (LOW/MEDIUM/HIGH gate)."""
    base = Path.cwd()
    ensure_dirs(base)
    job = load_job(job_json)

    c = CanonicalResume(canonical_json)
    scorer = ATSScorer(c)
    report = scorer.rejection_risk(job["description"])

    report_path = base / "data" / "ats-reports" / f"{job['job_id']}_ats.json"
    report_path.write_text(json.dumps(report, indent=2))

    gate = SubmissionGate(base / "data" / "decisions")
    decision = gate.decide(job["job_id"], report)

    typer.echo(f"Report: {report_path}")
    typer.echo(json.dumps(decision, indent=2))

@app.command()
def generate(job_json: Path = typer.Argument(..., exists=True),
             canonical_json: Path = typer.Option(Path("canonical_resume.json")),
             ollama_url: str = typer.Option("http://localhost:11435"),
             model: str = typer.Option("qwen2.5-coder:7b")):
    """Generate ATS resume + cover letter (text) from canonical resume."""
    base = Path.cwd()
    ensure_dirs(base)
    job = load_job(job_json)

    c = CanonicalResume(canonical_json)
    llm = OllamaLLM(ollama_url, model=model)

    rg = ResumeGenerator(c, llm, base / "data" / "resumes")
    cg = CoverLetterGenerator(c, llm, base / "data" / "cover-letters")

    resume_path = rg.generate_text_resume(job)
    cover_path = cg.generate(job)

    typer.echo(f"Resume: {resume_path}")
    typer.echo(f"Cover:  {cover_path}")

@app.command()
def review(job_json: Path = typer.Argument(..., exists=True),
           canonical_json: Path = typer.Option(Path("canonical_resume.json"))):
    """Interactive human review for MEDIUM-risk jobs."""
    base = Path.cwd()
    ensure_dirs(base)
    job = load_job(job_json)

    c = CanonicalResume(canonical_json)
    scorer = ATSScorer(c)
    report = scorer.rejection_risk(job["description"])

    gate = SubmissionGate(base / "data" / "decisions")
    decision = gate.decide(job["job_id"], report)

    if decision["action"] != "REVIEW_REQUIRED":
        typer.echo("No review required for this job (not MEDIUM risk).")
        typer.echo(json.dumps(decision, indent=2))
        raise typer.Exit()

    result = prompt_human_review(job, report, decision)
    if result == "approve":
        decision["action"] = "AUTO_APPLY"
        decision["reason"] = "Approved by human review"
    elif result == "skip":
        decision["action"] = "SKIP"
        decision["reason"] = "Rejected by human review"
    else:
        typer.echo("Quit.")
        raise typer.Exit()

    out = base / "data" / "decisions" / f"{job['job_id']}_decision.json"
    out.write_text(json.dumps(decision, indent=2))
    typer.echo(json.dumps(decision, indent=2))

@app.command()
def render(resume_txt: Path = typer.Argument(..., exists=True)):
    """Render a generated text resume into PDF + DOCX."""
    base = Path.cwd()
    ensure_dirs(base)
    rr = ResumeRenderer(base / "data" / "rendered")
    pdf = rr.render_pdf_from_text(resume_txt)
    docx = rr.render_docx_from_text(resume_txt)
    typer.echo(f"PDF:  {pdf}")
    typer.echo(f"DOCX: {docx}")

@app.command()
def weekly():
    """Weekly analytics summary (last 7 days)."""
    base = Path.cwd()
    ensure_dirs(base)
    summary = weekly_summary(base / "data" / "ats-reports", base / "data" / "decisions")
    typer.echo(json.dumps(summary, indent=2))

@app.command()
def recommend():
    """Recommend canonical resume tuning based on aggregated missing keywords."""
    base = Path.cwd()
    ensure_dirs(base)
    rec = tuning_recommendations(base / "data" / "ats-reports")
    typer.echo(json.dumps(rec, indent=2))

def main():
    app()

if __name__ == "__main__":
    main()
