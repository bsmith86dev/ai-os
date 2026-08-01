---
name: "source-command-aios-bench"
description: "Run latency benchmarks for LLM, STT, TTS, and retrieval; emit a summary"
---

# source-command-aios-bench

Use this skill when the user asks to run the migrated source command `aios-bench`.

## Command Template

Run the benchmark suite under `bench/` and summarize results.

## If `bench/run_all.py` exists

```bash
python bench/run_all.py --json bench/results/$(date +%Y-%m-%d).json
```

Then read the JSON and report p50/p95/p99 latency for each subsystem in a table:

| Subsystem | Test | p50 | p95 | p99 | Throughput |
|-|-|-|-|-|-|

## If the suite doesn't exist yet (early phase)

Run a minimal LLM latency probe:

```bash
time curl -sN http://localhost:8001/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen2.5:14b","messages":[{"role":"user","content":"say hi in one word"}],"stream":false}'
```

Report time-to-first-byte and total wall time. Tell the user that Phase 7 will extend coverage with pinned bench scripts.

## Always

- Don't write to `bench/results/` unless the directory already exists or the user explicitly asks
- Don't mutate model state (no `ollama pull`, no `docker restart`)
- If a service is parked by the GPU controller, note that and skip — don't force-load
