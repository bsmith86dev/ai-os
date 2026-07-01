.PHONY: help up down ps logs bench status health restart clean preflight gaming ai

COMPOSE := docker compose
PROJECT := ai-os

help:
	@echo "ai-os — local AI OS Makefile"
	@echo ""
	@echo "Usage:"
	@echo "  make up              Start all services"
	@echo "  make down            Stop all services"
	@echo "  make ps              Show running services"
	@echo "  make logs [SERVICE]  Tail logs (default: all; SERVICE=orchestrator, ai-detect, etc.)"
	@echo "  make status          Health snapshot: services, GPU, models"
	@echo "  make health          Full health check (compose readyz + endpoint tests)"
	@echo "  make restart         Restart all services"
	@echo "  make clean           Remove containers, networks, volumes (DESTRUCTIVE)"
	@echo "  make bench           Run latency benchmarks (LLM, STT, TTS, retrieval)"
	@echo "  make archive-cruft   Move stale files to archive/ (dry-run by default; add DRY_RUN=0)"
	@echo "  make preflight       Verify host setup (driver, CUDA, VRAM, disk)"
	@echo "  make rotate-secrets  Regenerate API keys and consent token (INTERACTIVE)"
	@echo "  make gaming          Stop GPU services so you can game (frees GPU VRAM)"
	@echo "  make ai              Restore GPU services after gaming"
	@echo ""

up:
	$(COMPOSE) up -d

down:
	$(COMPOSE) down

ps:
	$(COMPOSE) ps

logs:
	@if [ -z "$(SERVICE)" ]; then \
		$(COMPOSE) logs -f; \
	else \
		$(COMPOSE) logs -f $(SERVICE); \
	fi

status:
	@echo "=== Services ===" && \
	$(COMPOSE) ps --format "table {{.Service}}\t{{.Status}}" && \
	echo "" && \
	echo "=== GPU Usage ===" && \
	nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv || echo "nvidia-smi not available" && \
	echo "" && \
	echo "=== Key Endpoints ===" && \
	echo "Orchestrator: http://127.0.0.1:8001/healthz" && \
	echo "Detect:       http://127.0.0.1:8006/healthz" && \
	echo "STT:          http://127.0.0.1:8003/healthz" && \
	echo "TTS:          http://127.0.0.1:8004/healthz"

health:
	@echo "=== Compose Health ===" && \
	$(COMPOSE) ps && \
	echo "" && \
	echo "=== Endpoint Health ===" && \
	for endpoint in \
		"http://127.0.0.1:8001/healthz" \
		"http://127.0.0.1:8006/healthz" \
		"http://127.0.0.1:8003/healthz" \
		"http://127.0.0.1:8004/healthz"; do \
		echo -n "$$endpoint: "; \
		curl -s -m 3 "$$endpoint" | python3 -c "import sys,json; d=json.load(sys.stdin); print('OK' if d.get('ready',d.get('status')=='ok') else 'NOT READY')" 2>/dev/null || echo "DOWN"; \
	done

restart:
	$(COMPOSE) restart

clean:
	@echo "WARNING: This will remove containers, networks, and volumes."
	@read -p "Continue? (y/N) " -n 1 -r; echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		$(COMPOSE) down -v; \
		docker volume prune -f; \
		echo "Clean complete."; \
	else \
		echo "Cancelled."; \
	fi

bench:
	@if ! command -v pytest &> /dev/null; then \
		echo "pytest not found. Install with: pip install pytest requests"; \
		exit 1; \
	fi
	@echo "=== Latency Benchmarks ===" && \
	python3 -m pytest bench/ -v --tb=short 2>/dev/null || echo "No benchmarks found at bench/"

archive-cruft:
	@DRY_RUN=$${DRY_RUN:-1} python3 -c " \
import os, shutil, sys; \
from pathlib import Path; \
\
cruft = [ \
	'archive/scripts-stale', \
	'router', \
	'Memory_Ingestion', \
	'_backups_*', \
	'diag', \
	'*.bak', \
	'*.DISABLED*', \
	'ai_job_automation_tool.zip', \
	'*.legacy.nim', \
]; \
\
dry = int(os.getenv('DRY_RUN', 1)); \
os.makedirs('archive', exist_ok=True); \
\
for pattern in cruft: \
	for p in Path('.').glob(pattern): \
		if p.is_dir() or p.is_file(): \
			dst = Path('archive') / p.name; \
			print(f'{'[DRY-RUN] ' if dry else ''}Move {p} -> {dst}'); \
			if not dry and p.exists(): \
				if p.is_dir(): \
					shutil.rmtree(dst, ignore_errors=True); \
					shutil.move(str(p), str(dst)); \
				else: \
					shutil.copy2(str(p), str(dst)); \
" && \
if [ "$${DRY_RUN:-1}" = "1" ]; then \
	echo ""; \
	echo "Dry-run complete. To apply: make archive-cruft DRY_RUN=0"; \
fi

preflight:
	@echo "=== Preflight Checks ===" && \
	bash infra/scripts/preflight.sh

rotate-secrets:
	@echo "=== Rotating Secrets ===" && \
	bash infra/scripts/rotate-secrets.sh

gaming:
	@echo "Stopping GPU services — GPU is yours."
	docker stop ai-detect ai-hermes-vllm ai-ollama || true

ai:
	@echo "Restoring AI stack..."
	docker start ai-ollama ai-hermes-vllm ai-detect || true
	@echo "Restarting orchestrator to reset GPU controller state..."
	docker restart ai-orchestrator
	@echo "Ready. Orchestrator will wait for hermes-vllm and ollama before serving (allow ~2 min)."

.SILENT: help status
