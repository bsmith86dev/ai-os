from typing import Dict

def prompt_human_review(job: Dict, report: Dict, decision: Dict) -> str:
    print("\n=== HUMAN REVIEW REQUIRED ===")
    print(f"Company: {job['company']}")
    print(f"Title:   {job['title']}")
    print(f"URL:     {job.get('url','')}")
    print(f"ATS:     {report.get('ats_score_percent')}% | Risk: {report.get('risk_level')}")
    print(f"Reason:  {decision.get('reason')}\n")

    missing = report.get("missing_keywords", []) or []
    if missing:
        print("Top missing keywords (first 15):")
        print(", ".join(missing[:15]))
        print("")

    while True:
        resp = input("Approve apply? [y]es / [n]o / [q]uit: ").strip().lower()
        if resp in ("y", "yes"):
            return "approve"
        if resp in ("n", "no"):
            return "skip"
        if resp in ("q", "quit"):
            return "quit"
        print("Invalid choice.")
