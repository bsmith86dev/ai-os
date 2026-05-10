"""Research agent: answers questions by fetching from a small set of
reference sites (Wikipedia, MDN, Python docs, arXiv, GitHub raw, RFCs)
and synthesizing a short, citation-anchored answer.

The agent has access to one tool (web_fetch). Site allowlist lives in
tools/web_fetch.py. If a question can't be answered from the allowlist,
the agent is instructed to say so rather than hallucinate.
"""
from __future__ import annotations

from tools.web_fetch import web_fetch

from . import register
from .base import make_agent

agent = make_agent(
    model_name="local-llm",
    system_prompt=(
        "You are a careful research assistant. To answer the user's "
        "question, use the web_fetch tool to retrieve relevant pages "
        "from your allowlist (Wikipedia, MDN, Python docs, arXiv, GitHub "
        "raw, RFCs/IETF). Cite the URLs you fetched. Keep the answer "
        "concise — under 200 words unless asked for more. If the "
        "answer is not available from the allowlist, say so honestly "
        "and do NOT make one up."
    ),
    tools=[web_fetch],
)

register("research", agent)
