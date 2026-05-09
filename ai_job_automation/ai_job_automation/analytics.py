import json
from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter
from typing import Dict, List

def weekly_summary(reports_dir: Path, decisions_dir: Path) -> Dict:
    now = datetime.now()
    week_ago = now - timedelta(days=7)

    def recent_json(folder: Path) -> List[Dict]:
        out = []
        if not folder.exists():
            return out
        for p in folder.glob("*.json"):
            try:
                if datetime.fromtimestamp(p.stat().st_mtime) >= week_ago:
                    out.append(json.loads(p.read_text()))
            except Exception:
                continue
        return out

    reports = recent_json(reports_dir)
    decisions = recent_json(decisions_dir)

    risk_counts = Counter(d.get("risk_level","UNKNOWN") for d in decisions)
    action_counts = Counter(d.get("action","UNKNOWN") for d in decisions)

    scores = [r.get("ats_score_percent") for r in reports if isinstance(r.get("ats_score_percent"), (int,float))]
    avg_score = round(sum(scores)/len(scores), 2) if scores else None

    return {
        "window_days": 7,
        "reports_count": len(reports),
        "decisions_count": len(decisions),
        "avg_ats_score_percent": avg_score,
        "risk_counts": dict(risk_counts),
        "action_counts": dict(action_counts),
    }

def tuning_recommendations(reports_dir: Path) -> Dict:
    missing = Counter()
    if reports_dir.exists():
        for p in reports_dir.glob("*.json"):
            try:
                r = json.loads(p.read_text())
                for k in (r.get("missing_keywords", []) or [])[:40]:
                    missing[k] += 1
            except Exception:
                continue
    top = [{"keyword": k, "count": c} for k, c in missing.most_common(25)]
    return {"top_missing_keywords": top}
