"""Marks the repo root as pytest's rootdir so bare `pytest` (not just
`python3 -m pytest`) prepends the repo root to sys.path, letting tests
import orchestrator.*/safety.* with absolute imports."""
