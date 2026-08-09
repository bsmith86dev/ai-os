#!/bin/bash
# WSL2 Environment Check for AI-OS

echo "🔍 WSL2 Environment Check"
echo "═══════════════════════════════════════════════════════"

# Check WSL version
echo ""
echo "1. WSL Environment:"
if grep -qi microsoft /proc/version; then
    echo "   ✓ Running in WSL"
    if grep -qi WSL2 /proc/version; then
        echo "   ✓ WSL2 detected"
    else
        echo "   ⚠ WSL1 detected - WSL2 recommended"
    fi
else
    echo "   ✗ Not running in WSL"
fi

# Check Docker connectivity (via Docker Desktop)
echo ""
echo "2. Docker Desktop Connection:"
if docker ps >/dev/null 2>&1; then
    echo "   ✓ Docker daemon accessible"
    echo "   ✓ Docker Desktop is running"
else
    echo "   ✗ Cannot connect to Docker daemon"
    echo "   → Open Docker Desktop on Windows"
fi

# Check Python
echo ""
echo "3. Python Environment:"
PYTHON_VERSION=$(python3 --version 2>&1)
echo "   Version: $PYTHON_VERSION"
PYTHON_PATH=$(which python3)
echo "   Location: $PYTHON_PATH"

# Check user pip directory
if [ -d "$HOME/.local/lib" ]; then
    echo "   ✓ User pip directory exists: ~/.local/"
else
    echo "   ℹ User pip directory will be created on first install"
fi

# Check if pip is in PATH
if echo $PATH | grep -q "$HOME/.local/bin"; then
    echo "   ✓ ~/.local/bin in PATH"
else
    echo "   ⚠ ~/.local/bin not in PATH"
    echo "   → Add to ~/.bashrc: export PATH=\"\$HOME/.local/bin:\$PATH\""
fi

# Check current directory
echo ""
echo "4. Working Directory:"
echo "   Current: $(pwd)"
if [ -f "docker-compose.yml" ]; then
    echo "   ✓ docker-compose.yml found"
else
    echo "   ⚠ docker-compose.yml not found"
    echo "   → cd ~/ai-os"
fi

# Check running containers
echo ""
echo "5. Running Containers:"
CONTAINER_COUNT=$(docker ps --format "{{.Names}}" 2>/dev/null | wc -l)
echo "   Active containers: $CONTAINER_COUNT"

if [ $CONTAINER_COUNT -gt 0 ]; then
    docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}" | grep -E "ai-|NAMES"
fi

# Check RAG worker specifically
echo ""
echo "6. RAG Worker Status:"
if curl -s http://localhost:9101/health >/dev/null 2>&1; then
    echo "   ✓ RAG Worker responding on port 9101"
    HEALTH=$(curl -s http://localhost:9101/health | python3 -c "import sys, json; d=json.load(sys.stdin); print(f\"Points: {d.get('points_count', 0)}\")" 2>/dev/null)
    echo "   $HEALTH"
else
    echo "   ✗ RAG Worker not responding"
fi

# Check file system sharing
echo ""
echo "7. File System Setup:"
if [ -d "$HOME/ai-os/rag" ]; then
    echo "   ✓ RAG directory exists: ~/ai-os/rag/"
    ls -la ~/ai-os/rag/ | grep -E "inbox|processed|failed"
else
    echo "   ⚠ RAG directory not found"
fi

# Check Windows path access
echo ""
echo "8. Windows Integration:"
if [ -d "/mnt/c/Users" ]; then
    WINDOWS_USER=$(ls /mnt/c/Users | grep -v "Public\|Default" | head -1)
    echo "   ✓ Windows drive accessible: /mnt/c/"
    echo "   Windows user: $WINDOWS_USER"
    echo "   Documents: /mnt/c/Users/$WINDOWS_USER/Documents/"
else
    echo "   ⚠ Windows drive not mounted"
fi

echo ""
echo "═══════════════════════════════════════════════════════"
echo ""

# Recommendations
echo "📋 Setup Recommendations:"
echo ""

# Check if packages are installed
python3 -c "import requests" 2>/dev/null || echo "  [ ] Install: pip3 install --user requests"
python3 -c "import rich" 2>/dev/null || echo "  [ ] Install: pip3 install --user rich"
python3 -c "import bs4" 2>/dev/null || echo "  [ ] Install: pip3 install --user beautifulsoup4"

if ! echo $PATH | grep -q "$HOME/.local/bin"; then
    echo "  [ ] Add to PATH: echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.bashrc"
fi

if [ ! -d "$HOME/ai-os/job-automation" ]; then
    echo "  [ ] Create: mkdir -p ~/ai-os/job-automation"
fi

echo ""
echo "Run this script anytime to check your environment!"
