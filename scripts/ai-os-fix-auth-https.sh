#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

need(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing: $1"; }

need docker
need sed
need grep
need awk
need openssl
need date

cd /home/workbench/ai-os

BASE_DOMAIN="ai.local"
APPS=(auth openwebui n8n comfyui router stt tts qdrant)

# ---- Discover what Authelia config file is ACTUALLY mounted ----
STEP "Discover Authelia config mount"
AUTHELIA_ID="$(docker ps -qf name=ai-authelia || true)"
[[ -n "$AUTHELIA_ID" ]] || FAIL "ai-authelia container not found"

# Find the host path mounted to /config (or where configuration.yml lives)
MOUNTS="$(docker inspect "$AUTHELIA_ID" --format '{{range .Mounts}}{{println .Source "->" .Destination}}{{end}}')"
echo "$MOUNTS" | sed 's/^/  /'

# Prefer a mount destination that looks like authelia config dir
HOST_CFG_DIR=""
while read -r src arrow dst; do
  [[ "$arrow" == "->" ]] || continue
  if [[ "$dst" == "/config" || "$dst" == "/config/"* || "$dst" == "/etc/authelia" || "$dst" == "/etc/authelia/"* ]]; then
    HOST_CFG_DIR="$src"
    break
  fi
done < <(echo "$MOUNTS")

# Fallback: if your repo convention exists
if [[ -z "$HOST_CFG_DIR" ]]; then
  for d in \
    "/home/workbench/ai-os/data/authelia" \
    "/home/workbench/ai-os/data/authelia/config" \
    "/home/workbench/ai-os/config/authelia" \
    "/home/workbench/ai-os/configs/authelia"
  do
    if [[ -d "$d" ]]; then HOST_CFG_DIR="$d"; break; fi
  done
fi

[[ -n "$HOST_CFG_DIR" ]] || FAIL "Couldn't determine Authelia config dir on host."

PASS "Using host Authelia config dir: $HOST_CFG_DIR"

CFG_FILE=""
for f in \
  "$HOST_CFG_DIR/configuration.yml" \
  "$HOST_CFG_DIR/configuration.yaml" \
  "$HOST_CFG_DIR/config/configuration.yml" \
  "$HOST_CFG_DIR/config/configuration.yaml"
do
  if [[ -f "$f" ]]; then CFG_FILE="$f"; break; fi
done

# If none exist, create configuration.yml in the directory that is mounted
if [[ -z "$CFG_FILE" ]]; then
  CFG_FILE="$HOST_CFG_DIR/configuration.yml"
  touch "$CFG_FILE"
fi

STEP "Backup current Authelia config"
bak="${CFG_FILE}.bak.$(date +%F_%H%M%S)"
cp -a "$CFG_FILE" "$bak" || true
PASS "Backup: $bak"

# ---- Ensure Authelia secrets dir + secrets ----
STEP "Ensure Authelia secrets"
SECRETS_DIR="$HOST_CFG_DIR/secrets"
mkdir -p "$SECRETS_DIR"
chmod 700 "$SECRETS_DIR"

mksecret_hex64(){
  local f="$1"
  if [[ ! -s "$f" ]]; then
    (umask 077; head -c 64 /dev/urandom | xxd -p -c 256 | head -c 64 > "$f")
  fi
  [[ -s "$f" ]] || FAIL "Failed creating secret: $f"
}

mksecret_hex64 "$SECRETS_DIR/session_secret.txt"
mksecret_hex64 "$SECRETS_DIR/jwt_secret.txt"
mksecret_hex64 "$SECRETS_DIR/storage_encryption_key.txt"

SESSION_SECRET="$(cat "$SECRETS_DIR/session_secret.txt")"
JWT_SECRET="$(cat "$SECRETS_DIR/jwt_secret.txt")"
STORAGE_KEY="$(cat "$SECRETS_DIR/storage_encryption_key.txt")"
PASS "Secrets ready"

# ---- Write a clean Authelia config that WILL start ----
# This is a minimal-but-production-ish configuration:
# - file-based users db (users_database.yml)
# - redis session backend (you already have ai-redis)
# - storage in postgres (you already have ai-postgres) OR sqlite; we'll use sqlite to avoid DB schema friction
#   (If you already have postgres storage configured, swap it later.)
STEP "Write clean Authelia configuration.yml"
cat > "$CFG_FILE" <<EOF
theme: dark

server:
  address: tcp://0.0.0.0:9091

log:
  level: info

identity_validation:
  reset_password:
    jwt_secret: "${JWT_SECRET}"

authentication_backend:
  file:
    path: /config/users_database.yml
    password:
      algorithm: argon2id

access_control:
  default_policy: deny
  rules:
    - domain:
        - "auth.${BASE_DOMAIN}"
      policy: bypass
    - domain:
        - "openwebui.${BASE_DOMAIN}"
        - "n8n.${BASE_DOMAIN}"
        - "comfyui.${BASE_DOMAIN}"
        - "router.${BASE_DOMAIN}"
        - "stt.${BASE_DOMAIN}"
        - "tts.${BASE_DOMAIN}"
        - "qdrant.${BASE_DOMAIN}"
      policy: one_factor

session:
  secret: "${SESSION_SECRET}"
  cookies:
    - name: authelia_session
      domain: "${BASE_DOMAIN}"
      authelia_url: "https://auth.${BASE_DOMAIN}"
      default_redirection_url: "https://openwebui.${BASE_DOMAIN}"
      same_site: lax
  redis:
    host: ai-redis
    port: 6379

storage:
  encryption_key: "${STORAGE_KEY}"
  local:
    path: /config/db.sqlite3

notifier:
  filesystem:
    filename: /config/notification.txt
EOF
PASS "Authelia config written: $CFG_FILE"

# ---- Ensure users database exists (admin user) ----
STEP "Ensure Authelia users_database.yml exists (admin)"
USERS_DB="$HOST_CFG_DIR/users_database.yml"
if [[ ! -s "$USERS_DB" ]]; then
  # password: "ChangeMeNow!" hashed with argon2id via authelia normally, but to keep this script self-contained,
  # we will allow you to login after we generate a hash using the running container.
  cat > "$USERS_DB" <<EOF
users:
  admin:
    displayname: "Admin"
    password: "REPLACE_WITH_HASH"
    email: admin@${BASE_DOMAIN}
    groups:
      - admins
EOF
fi
PASS "users_database.yml present: $USERS_DB"

STEP "Generate an Argon2id hash inside the Authelia container and patch users_database.yml"
# Generate a random strong admin password (no prompts)
ADMIN_PASS="$(head -c 18 /dev/urandom | tr -dc 'A-Za-z0-9' | head -c 18)"
# authelia has a hash-password helper
HASH="$(docker exec "$AUTHELIA_ID" authelia crypto hash generate argon2 --password "$ADMIN_PASS" 2>/dev/null | awk -F': ' '/Digest/ {print $2}' || true)"
if [[ -z "$HASH" ]]; then
  # some versions output differently
  HASH="$(docker exec "$AUTHELIA_ID" authelia crypto hash generate argon2 --password "$ADMIN_PASS" 2>/dev/null | tail -n 1 | tr -d '\r' || true)"
fi
[[ -n "$HASH" ]] || FAIL "Failed to generate password hash in container"

# Replace placeholder
sed -i "s|password: \".*\"|password: \"${HASH}\"|g" "$USERS_DB"
PASS "Admin user set. Credentials:"
echo "  user: admin"
echo "  pass: ${ADMIN_PASS}"

# ---- Traefik TLS cert (self-signed) ----
STEP "Generate self-signed TLS cert for *.${BASE_DOMAIN}"
TRAEFIK_DIR="/home/workbench/ai-os/data/traefik"
CERT_DIR="${TRAEFIK_DIR}/certs"
mkdir -p "$CERT_DIR"

CRT="${CERT_DIR}/${BASE_DOMAIN}.crt"
KEY="${CERT_DIR}/${BASE_DOMAIN}.key"

if [[ ! -s "$CRT" || ! -s "$KEY" ]]; then
  openssl req -x509 -newkey rsa:2048 -nodes \
    -keyout "$KEY" -out "$CRT" -days 825 \
    -subj "/CN=${BASE_DOMAIN}" \
    -addext "subjectAltName=DNS:${BASE_DOMAIN},DNS:*.${BASE_DOMAIN}" >/dev/null 2>&1
fi
[[ -s "$CRT" && -s "$KEY" ]] || FAIL "Failed creating TLS cert/key"
PASS "TLS cert ready: $CRT"

# ---- Traefik config: enable :443 and load cert ----
STEP "Ensure Traefik dynamic TLS config"
DYN_DIR="${TRAEFIK_DIR}/dynamic"
mkdir -p "$DYN_DIR"
TLS_YML="${DYN_DIR}/tls.yml"
cat > "$TLS_YML" <<EOF
tls:
  certificates:
    - certFile: /certs/${BASE_DOMAIN}.crt
      keyFile: /certs/${BASE_DOMAIN}.key
EOF
PASS "Traefik TLS dynamic file written: $TLS_YML"

# We need to ensure Traefik container mounts:
# - certs to /certs
# - dynamic to /dynamic
# And exposes 443:443
#
# We'll create/patch a compose override that only touches traefik (non-destructive).
STEP "Create compose override: compose.https.yml for Traefik (adds 443 + mounts)"
OVR="/home/workbench/ai-os/compose.https.yml"
cat > "$OVR" <<EOF
services:
  traefik:
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - /home/workbench/ai-os/data/traefik/certs:/certs:ro
      - /home/workbench/ai-os/data/traefik/dynamic:/dynamic:ro
    command:
      - --entrypoints.web.address=:80
      - --entrypoints.websecure.address=:443
      - --providers.docker=true
      - --providers.docker.exposedbydefault=false
      - --providers.file.directory=/dynamic
      - --providers.file.watch=true
      - --api.dashboard=true
EOF
PASS "Override written: $OVR"

# ---- /etc/hosts for ai.local ----
STEP "Update /etc/hosts for *.${BASE_DOMAIN}"
for a in "${APPS[@]}"; do
  fqdn="${a}.${BASE_DOMAIN}"
  if ! grep -qE "(^|[[:space:]])${fqdn}([[:space:]]|$)" /etc/hosts; then
    echo "127.0.0.1 ${fqdn}" >> /etc/hosts
  fi
done
PASS "/etc/hosts updated"

# ---- Restart stack with override ----
STEP "Restart Traefik + Authelia with HTTPS override"
docker compose -f docker-compose.yml -f compose.https.yml up -d traefik >/dev/null
docker restart ai-authelia >/dev/null || true
sleep 3

STEP "Show status"
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}" | sed -n '1,40p'

STEP "Authelia logs (last 60)"
docker logs --tail 60 ai-authelia || true

echo
PASS "Use HTTPS URLs (browser will warn because self-signed):"
echo "  https://auth.${BASE_DOMAIN}"
echo "  https://openwebui.${BASE_DOMAIN}"
echo "  https://n8n.${BASE_DOMAIN}"
echo "  https://comfyui.${BASE_DOMAIN}"
echo "  https://router.${BASE_DOMAIN}"
echo "  https://stt.${BASE_DOMAIN}"
echo "  https://tts.${BASE_DOMAIN}"
echo "  https://qdrant.${BASE_DOMAIN}"
