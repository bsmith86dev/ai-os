#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/workbench/ai-os

PASS(){ echo -e "✅  $1"; }
WARN(){ echo -e "⚠️  $1"; }
FAIL(){ echo -e "❌  $1"; exit 1; }
STEP(){ echo -e "\n🔹 $1"; }

need(){ command -v "$1" >/dev/null 2>&1 || FAIL "Missing dependency: $1"; }
need docker
need grep
need sed
need date

# Locate Authelia config in your data dir (common patterns)
CFG_DIR="/home/workbench/ai-os/data/authelia"
CFG="$CFG_DIR/configuration.yml"

STEP "Locate Authelia configuration.yml"
if [[ ! -f "$CFG" ]]; then
  # try a couple common alternates
  for alt in \
    "/home/workbench/ai-os/data/authelia/configuration.yaml" \
    "/home/workbench/ai-os/config/authelia/configuration.yml" \
    "/home/workbench/ai-os/config/authelia/configuration.yaml"
  do
    if [[ -f "$alt" ]]; then
      CFG="$alt"
      CFG_DIR="$(dirname "$alt")"
      break
    fi
  done
fi

[[ -f "$CFG" ]] || FAIL "Couldn't find Authelia configuration file. Expected $CFG_DIR/configuration.yml (or common alternates)."

PASS "Found: $CFG"

STEP "Backup config"
bak="${CFG}.bak.$(date +%F_%H%M%S)"
cp -a "$CFG" "$bak"
PASS "Backup created: $bak"

STEP "Ensure secrets exist (jwt/session/storage)"
# We'll keep secrets in files for stability; Authelia can read *_FILE envs or config references depending on your setup.
SECRETS_DIR="/home/workbench/ai-os/data/authelia/secrets"
mkdir -p "$SECRETS_DIR"
chmod 700 "$SECRETS_DIR"

mksecret(){
  local f="$1"
  if [[ ! -s "$f" ]]; then
    # 64 char random hex is plenty for Authelia secrets
    (umask 077; head -c 64 /dev/urandom | tr -dc 'a-f0-9' | head -c 64 > "$f") || true
  fi
  [[ -s "$f" ]] || FAIL "Failed to create secret file: $f"
}

mksecret "$SECRETS_DIR/jwt_secret.txt"
mksecret "$SECRETS_DIR/session_secret.txt"
mksecret "$SECRETS_DIR/storage_encryption_key.txt"
PASS "Secrets ensured in: $SECRETS_DIR"

STEP "Patch configuration: add required session.cookies block if missing"
# Authelia error: "session: option 'cookies' is required"
# We'll inject a sane minimal cookies configuration under `session:` if cookies not present.

if grep -Eq '^[[:space:]]*session:[[:space:]]*$' "$CFG"; then
  if grep -Eq '^[[:space:]]*cookies:[[:space:]]*$' "$CFG"; then
    PASS "session.cookies already present; no patch needed."
  else
    # Insert cookies block right after the 'session:' line.
    # Domain should match what you’re using ( *.localhost via Traefik ). Authelia expects a domain.
    # For local dev: domain: localhost, authelia_url uses http.
    # SameSite lax is fine for reverse-proxy protected apps.
    tmp="$(mktemp)"
    awk '
      BEGIN{added=0}
      /^[[:space:]]*session:[[:space:]]*$/{
        print;
        if(!added){
          print "  cookies:";
          print "    - name: authelia_session";
          print "      domain: localhost";
          print "      authelia_url: http://auth.localhost";
          print "      default_redirection_url: http://openwebui.localhost";
          print "      same_site: lax";
          added=1;
        }
        next
      }
      {print}
    ' "$CFG" > "$tmp"
    mv "$tmp" "$CFG"
    PASS "Inserted session.cookies block under session:"

    # If session section didn't have a secret configured anywhere, add one (best-effort, non-destructive).
    # We’ll add `secret:` if missing directly under session: (not strictly required for the cookies error,
    # but required for a working session subsystem).
    if ! awk 'found&&/^[^ ]/{exit} found&&/^[[:space:]]*secret:/{print "HAVE"; exit} /^[[:space:]]*session:[[:space:]]*$/{found=1}' "$CFG" | grep -q HAVE; then
      tmp="$(mktemp)"
      awk -v sfile="$SECRETS_DIR/session_secret.txt" '
        BEGIN{in=0;done=0}
        /^[[:space:]]*session:[[:space:]]*$/ {print; in=1; next}
        in==1 && done==0 && $0 ~ /^[[:space:]]*cookies:[[:space:]]*$/ {
          # insert secret before cookies block
          print "  secret: \"'"$(cat "$SECRETS_DIR/session_secret.txt")"'\""
          print $0
          done=1
          next
        }
        /^[^ ]/ {in=0}
        {print}
      ' "$CFG" > "$tmp" || { rm -f "$tmp"; FAIL "Failed to patch session.secret"; }
      mv "$tmp" "$CFG"
      PASS "Added session.secret (inline) before cookies block"
    else
      PASS "session.secret already present; leaving it."
    fi
  fi
else
  WARN "No top-level 'session:' key found. Creating minimal session block at end."
  cat >> "$CFG" <<EOF

session:
  secret: "$(cat "$SECRETS_DIR/session_secret.txt")"
  cookies:
    - name: authelia_session
      domain: localhost
      authelia_url: http://auth.localhost
      default_redirection_url: http://openwebui.localhost
      same_site: lax
EOF
  PASS "Appended session + cookies block."
fi

STEP "Restart Authelia"
docker restart ai-authelia >/dev/null 2>&1 || true
sleep 2

STEP "Show Authelia status + last logs"
docker ps --filter "name=ai-authelia" --format "table {{.Names}}\t{{.Status}}"
echo
docker logs --tail 80 ai-authelia || true

PASS "Authelia fix applied."
