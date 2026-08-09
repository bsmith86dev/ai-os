#!/usr/bin/env bash
set -Eeuo pipefail

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

cd /home/workbench/ai-os

need(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing: $1"; }
need docker
need awk
need sed
need grep
need date

# === SET YOUR LOCAL DOMAIN HERE ===
# Must contain a dot. 'ai.local' is fine for a local-only production-ish setup.
BASE_DOMAIN="ai.local"

# Apps we route (keep aligned with your traefik labels/routes)
APPS=(auth openwebui n8n comfyui router stt tts qdrant)

# Authelia config location (common for your layout)
CFG="/home/workbench/ai-os/data/authelia/configuration.yml"
[[ -f "$CFG" ]] || FAIL "Missing Authelia config: $CFG"

STEP "Backup Authelia config"
bak="${CFG}.bak.$(date +%F_%H%M%S)"
cp -a "$CFG" "$bak"
PASS "Backup: $bak"

STEP "Ensure secret files exist"
SECRETS_DIR="/home/workbench/ai-os/data/authelia/secrets"
mkdir -p "$SECRETS_DIR"
chmod 700 "$SECRETS_DIR"

mksecret(){
  local f="$1"
  if [[ ! -s "$f" ]]; then
    (umask 077; head -c 64 /dev/urandom | tr -dc 'a-f0-9' | head -c 64 > "$f") || true
  fi
  [[ -s "$f" ]] || FAIL "Failed creating secret: $f"
}
mksecret "$SECRETS_DIR/session_secret.txt"
PASS "Secrets OK"

SESSION_SECRET="$(cat "$SECRETS_DIR/session_secret.txt")"

STEP "Remove any legacy/invalid session keys that conflict"
# Remove legacy session.default_redirection_url if present (Authelia says it's not supported with cookies array)
# Also remove any existing session.cookies block - we will recreate cleanly.
tmp="$(mktemp)"
awk '
  BEGIN{in_session=0; skip_block=0}
  /^[^ ]/ {in_session=0}
  /^[[:space:]]*session:[[:space:]]*$/ {in_session=1; print; next}
  in_session==1 {
    # drop legacy global default_redirection_url under session:
    if ($0 ~ /^[[:space:]]*default_redirection_url:[[:space:]]*/) next

    # drop existing cookies block under session:
    if ($0 ~ /^[[:space:]]*cookies:[[:space:]]*$/) {skip_block=1; next}

    if (skip_block==1) {
      # keep skipping until we hit a line that is not indented as cookies children (i.e. <= 2 spaces indent)
      # cookies children are typically 4+ spaces; when we see 2 spaces then it's a sibling key -> stop skipping
      if ($0 ~ /^[[:space:]]{2}[^[:space:]]/) {skip_block=0}
      else next
    }
  }
  print
' "$CFG" > "$tmp"
mv "$tmp" "$CFG"
PASS "Legacy session keys cleaned"

STEP "Inject correct session config with valid domain + HTTPS URLs"
# Authelia requires:
# - domain must contain a dot (ai.local)
# - URLs must be https://
# - default_redirection_url must be per cookie, not global
#
# We also add session.secret (required for sessions).

tmp="$(mktemp)"
awk -v domain="$BASE_DOMAIN" -v secret="$SESSION_SECRET" '
  BEGIN{done=0}
  /^[[:space:]]*session:[[:space:]]*$/{
    print "session:"
    print "  secret: \"" secret "\""
    print "  cookies:"
    print "    - name: authelia_session"
    print "      domain: " domain
    print "      authelia_url: https://auth." domain
    print "      default_redirection_url: https://openwebui." domain
    print "      same_site: lax"
    done=1
    # skip any old session block lines until next top-level key
    while ((getline line) > 0) {
      if (line ~ /^[^ ]/) { print line; break }
    }
    next
  }
  {print}
  END{
    if (done==0) {
      print ""
      print "session:"
      print "  secret: \"" secret "\""
      print "  cookies:"
      print "    - name: authelia_session"
      print "      domain: " domain
      print "      authelia_url: https://auth." domain
      print "      default_redirection_url: https://openwebui." domain
      print "      same_site: lax"
    }
  }
' "$CFG" > "$tmp"
mv "$tmp" "$CFG"
PASS "session.cookies patched to domain ${BASE_DOMAIN} with HTTPS URLs"

STEP "Update /etc/hosts with local domain routes (non-destructive)"
# We add entries if missing, pointing to localhost
HOSTS_LINE="127.0.0.1"
for a in "${APPS[@]}"; do
  fqdn="${a}.${BASE_DOMAIN}"
  if ! grep -qE "(^|[[:space:]])${fqdn}([[:space:]]|$)" /etc/hosts; then
    echo "${HOSTS_LINE} ${fqdn}" >> /etc/hosts
  fi
done
PASS "/etc/hosts updated for *.${BASE_DOMAIN}"

STEP "Restart Authelia"
docker restart ai-authelia >/dev/null 2>&1 || true
sleep 2

STEP "Show Authelia status + last logs"
docker ps --filter "name=ai-authelia" --format "table {{.Names}}\t{{.Status}}"
echo
docker logs --tail 80 ai-authelia || true

echo
PASS "If Authelia is now Up/healthy, use these URLs:"
echo "  https://auth.${BASE_DOMAIN}"
echo "  https://openwebui.${BASE_DOMAIN}"
echo "  https://n8n.${BASE_DOMAIN}"
echo "  https://comfyui.${BASE_DOMAIN}"
echo "  https://router.${BASE_DOMAIN}"
echo "  https://stt.${BASE_DOMAIN}"
echo "  https://tts.${BASE_DOMAIN}"
echo "  https://qdrant.${BASE_DOMAIN}"

WARN "NOTE: Your Traefik must be serving HTTPS (TLS). If Traefik is HTTP-only right now, Authelia will still refuse."
WARN "If Traefik is HTTP-only, the next fix is enabling TLS (self-signed or mkcert) in Traefik and routing auth/openwebui via https."
