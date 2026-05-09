---
description: Show ai-os stack health — docker services, GPU usage, model load state, key endpoints
allowed-tools: Bash(docker compose ps:*), Bash(docker ps:*), Bash(docker stats:*), Bash(nvidia-smi:*), Bash(curl:*)
---

Run a quick health check of the local ai-os stack and report a one-page summary.

Steps (run in parallel where independent):

1. `docker compose ps --format 'table {{.Name}}\t{{.Status}}\t{{.Ports}}'` — service state, ports, health
2. `nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader` — GPU usage. If unavailable, report "GPU not visible" and continue.
3. `curl -sf -m 3 http://localhost:11434/api/tags | head -c 4000` — Ollama models loaded (HTTP 200 = healthy)
4. `curl -sf -m 3 http://localhost:8001/healthz` — orchestrator (404 / connection refused is fine — just report it)
5. `curl -sf -m 3 http://localhost:6333/healthz` — Qdrant
6. `curl -sf -m 3 http://localhost:8002/v1/models` — vLLM vision (may be parked by GPU controller; that's expected)

Output:
- One paragraph overview ("X of N services up, GPU at Y% util, …")
- A status table with columns: service, state, port, health
- Flag in **bold** anything `Exited`, `Restarting`, or `unhealthy`

Don't try to fix anything. Just report.
