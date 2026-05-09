---
description: Scaffold a new pydantic-ai agent under orchestrator/agents/<name>/
argument-hint: <agent-name> [--description "what it does"]
allowed-tools: Read, Write, Edit, Glob, Bash(mkdir:*), Bash(ls:*)
---

Scaffold a new agent in the orchestrator. Argument: `$ARGUMENTS`.

## Steps

1. **Validate the name.** Take the first whitespace-delimited token from `$ARGUMENTS` as the agent name. It must match `^[a-z][a-z0-9_]*$` (snake_case, starts with a letter, no hyphens). Refuse otherwise.

2. **Check it doesn't exist.** If `orchestrator/agents/<name>/` already exists, refuse and tell the user to pick a different name or delete the existing dir first.

3. **Check Phase 4 is in place.** If `orchestrator/agents/__init__.py` doesn't exist, this command depends on Phase 4 (memory + agent framework). Tell the user and stop.

4. **Create files**:
   - `orchestrator/agents/<name>/__init__.py` — exports the agent: `from .agent import agent`
   - `orchestrator/agents/<name>/agent.py` — pydantic-ai `Agent` definition; system prompt is a TODO; binds to the default LiteLLM router
   - `orchestrator/agents/<name>/tools.py` — empty `tools = []` placeholder
   - `tests/agents/test_<name>.py` — pytest skeleton with one passing smoke test that imports the agent

5. **Register the agent.** Read `orchestrator/agents/__init__.py`, append `from . import <name>` and add to the registry dict if there is one. Match the existing style.

6. **Report**:
   - List of paths created
   - The `from orchestrator.agents.<name> import agent` import line
   - Next steps: write the system prompt, define the tools, run `pytest tests/agents/test_<name>.py`

## Conventions to mirror

If other agents already exist under `orchestrator/agents/`, copy their structure exactly — same filenames, same docstring shape, same registry-registration pattern.

## Don't

- Don't write business logic. The skeleton is a stub.
- Don't run pytest — let the user verify.
- Don't commit.
