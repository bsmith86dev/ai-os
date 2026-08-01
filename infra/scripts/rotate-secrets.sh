#!/bin/bash
# ai-os secret rotation — regenerates internal-only secrets.
#
# Rotates (locally-generated, no external coordination):
#   - N8N_ENCRYPTION_KEY
#   - POSTGRES_PASSWORD
#   - AIOS_CONSENT_HMAC_KEY (WARNING: invalidates all existing consent tokens)
#   - LITELLM_MASTER_KEY
#   - LIBRECHAT_JWT_SECRET
#   - LIBRECHAT_JWT_REFRESH_SECRET
#   - GRAFANA_ADMIN_PASSWORD
#
# Does NOT rotate (requires manual action in vendor consoles):
#   - OPENAI_API_KEY
#   - ANTHROPIC_API_KEY
#   - NGC_API_KEY
#   - CF_API_KEY
#
# Backs up the previous .env to .env.bak.<timestamp> before writing.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENV_FILE="$REPO_ROOT/.env"
BACKUP="$ENV_FILE.bak.$(date +%Y%m%d-%H%M%S)"

if [ ! -f "$ENV_FILE" ]; then
    echo "ERROR: $ENV_FILE not found. Copy .env.example and fill in first."
    exit 1
fi

echo "================================================================"
echo "ai-os secret rotation"
echo "================================================================"
echo ""
echo "This will rotate INTERNAL secrets in $ENV_FILE"
echo "External API keys (OPENAI, ANTHROPIC, NGC, CF) are NOT touched."
echo ""
echo "WARNING: Rotating AIOS_CONSENT_HMAC_KEY invalidates every"
echo "previously-issued voice/face consent token."
echo ""
read -p "Continue? (y/N) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Cancelled."
    exit 0
fi

cp "$ENV_FILE" "$BACKUP"
echo "Backed up to: $BACKUP"
echo ""

rotate() {
    local var="$1"
    local generator="$2"
    local new_value
    new_value=$(eval "$generator")

    if grep -q "^${var}=" "$ENV_FILE"; then
        sed -i "s|^${var}=.*|${var}=${new_value}|" "$ENV_FILE"
        echo "  [✓] $var rotated"
    else
        echo "${var}=${new_value}" >> "$ENV_FILE"
        echo "  [+] $var added"
    fi
}

GEN_HEX64='python3 -c "import secrets; print(secrets.token_hex(32))"'
GEN_HEX128='python3 -c "import secrets; print(secrets.token_hex(64))"'
GEN_URL48='python3 -c "import secrets; print(secrets.token_urlsafe(48))"'
GEN_URL24='python3 -c "import secrets; print(secrets.token_urlsafe(24))"'
GEN_LITELLM='python3 -c "import secrets; print(\"sk-aios-\" + secrets.token_urlsafe(48))"'

echo "Rotating internal secrets..."
rotate "N8N_ENCRYPTION_KEY" "$GEN_HEX64"
rotate "POSTGRES_PASSWORD" "$GEN_URL24"
rotate "AIOS_CONSENT_HMAC_KEY" "$GEN_URL48"
rotate "LITELLM_MASTER_KEY" "$GEN_LITELLM"
rotate "LIBRECHAT_JWT_SECRET" "$GEN_HEX128"
rotate "LIBRECHAT_JWT_REFRESH_SECRET" "$GEN_HEX128"
rotate "GRAFANA_ADMIN_PASSWORD" "$GEN_URL24"

echo ""
echo "================================================================"
echo "Rotation complete. Restart services to apply:"
echo "  docker compose down && docker compose up -d"
echo ""
echo "Backup preserved at: $BACKUP"
echo "After verifying the stack restarts cleanly, delete the backup:"
echo "  rm '$BACKUP'"
echo "================================================================"
