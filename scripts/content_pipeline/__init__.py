"""Content pipeline first slice: topic + sources -> assembled video.

See docs/superpowers/specs/2026-08-04-content-pipeline-first-slice-design.md
for the full design. Every module here talks to the orchestrator/TTS/STT
services only over HTTP — never by importing their internals."""

from .profiles import PROFILES, QualityProfile, get_profile

__all__ = ["PROFILES", "QualityProfile", "get_profile"]
