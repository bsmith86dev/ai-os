#!/usr/bin/env python3
"""
complete-assignment — call LiteLLM with full assignment context and save all deliverables.

Usage:
    python3 scripts/complete-assignment.py <project> [assignment-id]

    project       = subfolder name under workspace/
    assignment-id = subfolder name under assignments/  (defaults to project name)

Output (all written automatically):
    workspace/<project>/app_student_fixed.py
    assignments/<assignment-id>/output/report.md
    assignments/<assignment-id>/output/Task1_Report.docx  (if pandoc is available)
    assignments/<assignment-id>/output/raw_response.txt   (full LLM output for reference)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import httpx

# ── config ────────────────────────────────────────────────────────────────────
LITELLM_BASE = os.getenv("LITELLM_BASE", "http://localhost:4000")
LITELLM_MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "")
MODEL = os.getenv("ASSIGN_LLM_MODEL", "local-hermes")

# Files to always include in full
PRIORITY_FILES = {"app_student.py", "test_run.py", "prompt.md", "rubric.md",
                  "static_analysis_report.txt", "Rental_App_Student.txt",
                  "Rental_App_Student.log"}

# Cap large supporting files so we stay inside the context window
SUPPORT_CAP = 4000   # characters
TOTAL_CAP   = 28000  # total context cap (leaves room for the prompt + response)


# ── helpers ───────────────────────────────────────────────────────────────────

def read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        return ""


def collect_context(workspace: Path, assignment: Path) -> str:
    sections: list[tuple[int, str, str]] = []   # (priority, label, content)

    # Assignment control files
    for fname in ["prompt.md", "rubric.md"]:
        p = assignment / fname
        if p.exists():
            sections.append((0, fname, read(p)))

    # Assignment support files
    files_dir = assignment / "files"
    if files_dir.exists():
        for p in sorted(files_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".txt", ".md", ".log"}:
                content = read(p)
                cap = None if p.name in PRIORITY_FILES else SUPPORT_CAP
                sections.append((1, p.name, content[:cap] if cap else content))

    # Code files from workspace
    if workspace.exists():
        for p in sorted(workspace.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() not in {".py", ".txt", ".md", ".sh", ".html"}:
                continue
            # skip templates — too much HTML noise
            if "templates" in str(p.relative_to(workspace)):
                continue
            rel = str(p.relative_to(workspace))
            priority = 0 if p.name in PRIORITY_FILES else 2
            content = read(p)
            cap = None if p.name in PRIORITY_FILES else SUPPORT_CAP
            sections.append((priority, rel, content[:cap] if cap else content))

    # Sort by priority then name, deduplicate labels
    seen: set[str] = set()
    out: list[str] = []
    total = 0
    for _, label, content in sorted(sections, key=lambda x: (x[0], x[1])):
        if label in seen or not content:
            continue
        seen.add(label)
        block = f"=== {label} ===\n{content}"
        if total + len(block) > TOTAL_CAP:
            print(f"  [context cap reached — skipping {label}]")
            continue
        out.append(block)
        total += len(block)

    print(f"  Context assembled: {total:,} characters across {len(out)} files")
    return "\n\n".join(out)


def call_llm(context: str) -> str:
    headers: dict = {}
    if LITELLM_MASTER_KEY:
        headers["Authorization"] = f"Bearer {LITELLM_MASTER_KEY}"

    prompt = f"""You are completing a graded university software security assignment.
Read ALL provided files carefully before generating output.

--- PROVIDED FILES ---
{context}
--- END FILES ---

Generate exactly two deliverables in this order:

DELIVERABLE 1 — Complete modified Python application.
Requirements:
- Keep all existing functionality intact
- Add a logging setup that writes to "Troubleshooting_studentID.log" with timestamp, event, action, and log level (INFO/WARNING/ERROR)
- Add try/except blocks for TWO expected runtime errors; log the first as WARNING, the second as ERROR
- Add TWO assertion statements, each immediately followed by logger.info() confirming the assertion passed
- Fix every security vulnerability identified in static_analysis_report.txt
- Output the complete file between EXACTLY these markers (nothing else on those lines):
===PYTHON_START===
<complete python code here>
===PYTHON_END===

DELIVERABLE 2 — Written report in professional markdown.
Cover every rubric criterion in order:
A1. Description of static code analysis and its purpose in secure development
A2. Five types of issues static code analysis is designed to detect
A3. Five specific issues found in app_student.py during manual review and why each matters for security
B1-B3. How logging, try/except blocks, and assertions were implemented in the modified code (be specific — quote actual code)
B5. Description of four test cases from test_run.py that validate the application
C1a. How log entries revealed system issues or unexpected behavior
C1b. Two specific abnormal patterns or vulnerabilities found in the network_security_log.txt with findings
C2a. Debugging techniques used (logging, step-by-step analysis)
C2b. For each of the four test screenshots: which defect was identified and what fix was applied
C3. Defensive coding explanation — how input validation, exception handling, and assertions prevent misuse
C4. Summary of what static code analysis can detect in a codebase
D. Sources section with in-text citations

Begin the report section with this exact marker on its own line:
===REPORT_START===
"""

    print(f"  Calling {MODEL}... (this may take 1-3 minutes)")
    with httpx.Client(timeout=300) as c:
        resp = c.post(
            f"{LITELLM_BASE}/v1/chat/completions",
            json={"model": MODEL, "messages": [{"role": "user", "content": prompt}]},
            headers=headers,
        )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def extract_python(response: str) -> str:
    if "===PYTHON_START===" in response and "===PYTHON_END===" in response:
        return response.split("===PYTHON_START===")[1].split("===PYTHON_END===")[0].strip()
    # fallback: first ```python block
    if "```python" in response:
        return response.split("```python")[1].split("```")[0].strip()
    return ""


def extract_report(response: str) -> str:
    if "===REPORT_START===" in response:
        return response.split("===REPORT_START===", 1)[1].strip()
    # fallback: everything after the Python block
    if "===PYTHON_END===" in response:
        return response.split("===PYTHON_END===", 1)[1].strip()
    return response


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    project       = sys.argv[1]
    assignment_id = sys.argv[2] if len(sys.argv) > 2 else project

    base       = Path(__file__).parent.parent
    workspace  = base / "workspace"  / project
    assignment = base / "assignments" / assignment_id
    output_dir = assignment / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[1/4] Collecting context...")
    context = collect_context(workspace, assignment)

    print(f"\n[2/4] Generating deliverables...")
    response = call_llm(context)

    print(f"\n[3/4] Saving files...")

    # Raw response (always save — useful if parsing fails)
    raw_path = output_dir / "raw_response.txt"
    raw_path.write_text(response)
    print(f"  Raw response  → {raw_path}")

    # Modified Python code
    code = extract_python(response)
    if code:
        code_path = workspace / "app_student_fixed.py"
        code_path.write_text(code)
        print(f"  Modified code → {code_path}")
    else:
        print("  WARNING: Could not extract Python code — check raw_response.txt")

    # Report markdown
    report = extract_report(response)
    report_path = output_dir / "report.md"
    report_path.write_text(report)
    print(f"  Report (md)   → {report_path}")

    # Convert to .docx
    print(f"\n[4/4] Converting to .docx...")
    docx_path = output_dir / "Task1_Report.docx"
    try:
        subprocess.run(["pandoc", str(report_path), "-o", str(docx_path)], check=True)
        print(f"  Report (docx) → {docx_path}")
    except FileNotFoundError:
        print("  pandoc not found — install with: sudo apt install pandoc")
    except subprocess.CalledProcessError as e:
        print(f"  pandoc failed: {e}")

    print(f"""
Done! Deliverables:
  Modified code : workspace/{project}/app_student_fixed.py
  Report (md)   : assignments/{assignment_id}/output/report.md
  Report (docx) : assignments/{assignment_id}/output/Task1_Report.docx
  Raw output    : assignments/{assignment_id}/output/raw_response.txt
""")


if __name__ == "__main__":
    main()
