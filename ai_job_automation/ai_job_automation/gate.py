import json
from pathlib import Path
from typing import Dict

class SubmissionGate:
    def __init__(self, decisions_dir: Path):
        self.decisions_dir = decisions_dir
        self.decisions_dir.mkdir(parents=True, exist_ok=True)

    def decide(self, job_id: str, report: Dict) -> Dict:
        risk = report.get("risk_level", "HIGH")
        if risk == "LOW":
            action, reason = "AUTO_APPLY", "Low ATS rejection risk"
        elif risk == "MEDIUM":
            action, reason = "REVIEW_REQUIRED", "Moderate ATS risk - human review recommended"
        else:
            action, reason = "SKIP", "High ATS rejection risk"
        decision = {"job_id": job_id, "risk_level": risk, "action": action, "reason": reason}
        out = self.decisions_dir / f"{job_id}_decision.json"
        out.write_text(json.dumps(decision, indent=2))
        return decision
