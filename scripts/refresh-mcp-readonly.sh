#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

AI_OS="${AI_OS:-$HOME/ai-os}"
BLERDMH_REPO="${BLERDMH_REPO:-$HOME/CSLAB/SOC/blerdmh-lab}"
MIRROR_ROOT="$AI_OS/mcp-readonly"
PUBLISH_ROOT="$MIRROR_ROOT/repos"
BACKUP_ROOT="$AI_OS/.mcp-readonly.previous"

for command in docker rsync realpath grep find git sort; do
  command -v "$command" >/dev/null || {
    echo "Required command missing: $command" >&2
    exit 1
  }
done

AI_OS="$(realpath "$AI_OS")"
BLERDMH_REPO="$(realpath "$BLERDMH_REPO")"

[[ "$AI_OS" == "$HOME/ai-os" ]] || {
  echo "Unexpected ai-os path: $AI_OS" >&2
  exit 1
}

[[ "$BLERDMH_REPO" == "$HOME/CSLAB/SOC/blerdmh-lab" ]] || {
  echo "Refusing unexpected blerdmh source: $BLERDMH_REPO" >&2
  exit 1
}

case "$BLERDMH_REPO" in
  "$HOME/.secrets/"*|/mnt/wslg/*)
    echo "Refusing sensitive or duplicate source: $BLERDMH_REPO" >&2
    exit 1
    ;;
esac

STAGE_ROOT="$(mktemp -d "$AI_OS/.mcp-readonly.stage.XXXXXX")"

remove_generated_tree() {
  local target="$1"

  case "$target" in
    "$AI_OS"/.mcp-readonly.stage.*|"$AI_OS/.mcp-readonly.previous"|"$AI_OS/mcp-readonly/repos")
      ;;
    *)
      echo "Refusing to remove unexpected path: $target" >&2
      exit 1
      ;;
  esac

  [[ -e "$target" ]] || return 0
  chmod -R u+w -- "$target" 2>/dev/null || true
  rm -rf --one-file-system -- "$target"
}

cleanup() {
  case "$STAGE_ROOT" in
    "$AI_OS"/.mcp-readonly.stage.*)
      remove_generated_tree "$STAGE_ROOT"
      ;;
  esac
}
trap cleanup EXIT

mkdir -p \
  "$STAGE_ROOT/repos/ai-os" \
  "$STAGE_ROOT/repos/blerdmh-lab"

rsync_options=(
  -a
  --delete
  --ignore-missing-args
  --max-size=5m
  --safe-links
  --no-devices
  --no-specials
  --exclude='.git/'
  --exclude='**/.git/***'
  --exclude='.svn/'
  --exclude='.hg/'
  --exclude='.[Ee][Nn][Vv]'
  --exclude='.[Ee][Nn][Vv].*'
  --exclude='*.[Ee][Nn][Vv]'
  --exclude='.ssh/'
  --exclude='**/.ssh/***'
  --exclude='.gnupg/'
  --exclude='**/.gnupg/***'
  --exclude='.aws/'
  --exclude='**/.aws/***'
  --exclude='.azure/'
  --exclude='**/.azure/***'
  --exclude='.kube/'
  --exclude='**/.kube/***'
  --exclude='.secrets/'
  --exclude='**/.[Ss][Ee][Cc][Rr][Ee][Tt][Ss]/***'
  --exclude='*.[Ss][Ee][Cc][Rr][Ee][Tt][Ss].*'
  --exclude='secrets/'
  --exclude='**/[Ss][Ee][Cc][Rr][Ee][Tt][Ss]/***'
  --exclude='*[Vv][Aa][Uu][Ll][Tt]*'
  --exclude='credentials/'
  --exclude='**/[Cc][Rr][Ee][Dd][Ee][Nn][Tt][Ii][Aa][Ll][Ss]/***'
  --exclude='private/'
  --exclude='**/[Pp][Rr][Ii][Vv][Aa][Tt][Ee]/***'
  --exclude='data/'
  --exclude='**/[Dd][Aa][Tt][Aa]/***'
  --exclude='db/'
  --exclude='**/[Dd][Bb]/***'
  --exclude='database/'
  --exclude='**/[Dd][Aa][Tt][Aa][Bb][Aa][Ss][Ee]/***'
  --exclude='databases/'
  --exclude='**/[Dd][Aa][Tt][Aa][Bb][Aa][Ss][Ee][Ss]/***'
  --exclude='storage/'
  --exclude='state/'
  --exclude='runtime/'
  --exclude='uploads/'
  --exclude='downloads/'
  --exclude='backup/'
  --exclude='backups/'
  --exclude='logs/'
  --exclude='log/'
  --exclude='tmp/'
  --exclude='temp/'
  --exclude='cache/'
  --exclude='.cache/'
  --exclude='**/[Cc][Aa][Cc][Hh][Ee]/***'
  --exclude='**/.[Cc][Aa][Cc][Hh][Ee]/***'
  --exclude='hf-cache/'
  --exclude='**/[Hh][Ff]-[Cc][Aa][Cc][Hh][Ee]/***'
  --exclude='models/'
  --exclude='.models/'
  --exclude='node_modules/'
  --exclude='**/[Nn][Oo][Dd][Ee]_[Mm][Oo][Dd][Uu][Ll][Ee][Ss]/***'
  --exclude='.venv/'
  --exclude='venv/'
  --exclude='__pycache__/'
  --exclude='.pytest_cache/'
  --exclude='.mypy_cache/'
  --exclude='.ruff_cache/'
  --exclude='.tox/'
  --exclude='.nox/'
  --exclude='.next/'
  --exclude='.terraform/'
  --exclude='.terragrunt-cache/'
  --exclude='dist/'
  --exclude='build/'
  --exclude='coverage/'
  --exclude='target/'
  --exclude='outputs/'
  --exclude='mcp-readonly/'
  --exclude='.mcp-readonly.*'
  --exclude='*[Ss][Ee][Cc][Rr][Ee][Tt]*'
  --exclude='*[Cc][Rr][Ee][Dd][Ee][Nn][Tt][Ii][Aa][Ll]*'
  --exclude='*[Pp][Aa][Ss][Ss][Ww][Oo][Rr][Dd]*'
  --exclude='*[Pp][Aa][Ss][Ss][Ww][Dd]*'
  --exclude='*[Tt][Oo][Kk][Ee][Nn]*'
  --exclude='*.pem'
  --exclude='*.key'
  --exclude='*.p12'
  --exclude='*.pfx'
  --exclude='*.jks'
  --exclude='*.keystore'
  --exclude='*.kdbx'
  --exclude='*.gpg'
  --exclude='*.age'
  --exclude='id_rsa*'
  --exclude='id_ed25519*'
  --exclude='id_ecdsa*'
  --exclude='id_dsa*'
  --exclude='authorized_keys'
  --exclude='known_hosts'
  --exclude='*.sqlite'
  --exclude='*.sqlite3'
  --exclude='*.db'
  --exclude='*.rdb'
  --exclude='*.log'
  --exclude='*.pid'
  --exclude='*.sock'
  --exclude='*.tfstate'
  --exclude='*.tfstate.*'
  --exclude='*.kubeconfig'
  --exclude='*.ovpn'
)

copy_tracked_files() {
  local source="$1"
  local destination="$2"
  local label="$3"

  [[ "$(git -C "$source" rev-parse --show-toplevel)" == "$source" ]] || {
    echo "Refusing non-root Git source: $source" >&2
    exit 1
  }

  echo "Creating tracked-files-only $label snapshot..."
  git -C "$source" ls-files -z --cached |
    rsync "${rsync_options[@]}" \
      --from0 \
      --files-from=- \
      --relative \
      "$source/" "$destination/"
}

copy_tracked_files "$AI_OS" "$STAGE_ROOT/repos/ai-os" "ai-os"
copy_tracked_files "$BLERDMH_REPO" "$STAGE_ROOT/repos/blerdmh-lab" "blerdmh-lab"

unsafe_path="$(
  find "$STAGE_ROOT/repos" \
    \( -type d \
       \( -iname '.ssh' \
          -o -iname '.gnupg' \
          -o -iname '.aws' \
          -o -iname '.azure' \
          -o -iname '.kube' \
          -o -iname '.secrets' \
          -o -iname 'secrets' \
          -o -iname 'credentials' \
          -o -iname 'private' \
          -o -iname 'data' \
          -o -iname 'db' \
          -o -iname 'database' \
          -o -iname 'databases' \
          -o -iname 'cache' \
          -o -iname '.cache' \
          -o -iname 'hf-cache' \
          -o -iname 'node_modules' \) \
       -o -type f \
       \( -iname '.env*' \
          -o -iname '*secret*' \
          -o -iname '*credential*' \
          -o -iname '*password*' \
          -o -iname '*passwd*' \
          -o -iname '*token*' \
          -o -iname '*.pem' \
          -o -iname '*.key' \
          -o -iname '*.p12' \
          -o -iname '*.pfx' \
          -o -iname '*.kdbx' \
          -o -iname 'id_rsa*' \
          -o -iname 'id_ed25519*' \
          -o -iname 'authorized_keys' \) \) \
    -print -quit
)"

[[ -z "$unsafe_path" ]] || {
  echo "Refusing snapshot; unsafe path remained: $unsafe_path" >&2
  exit 1
}

secret_pattern='-----BEGIN ([A-Z0-9 ]+ )?PRIVATE KEY-----|\$ANSIBLE_VAULT;|AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|xox[baprs]-[A-Za-z0-9-]{20,}|sk-(proj-)?[A-Za-z0-9_-]{20,}'
literal_secret_pattern='(password|passwd|secret|token|api[_-]?key|access[_-]?key|client[_-]?secret|private[_-]?key)[[:space:]]*[:=][[:space:]]*[[:punct:]]?[[:alnum:]/+_.:@-]{8,}'

mapfile -d '' flagged_files < <(
  {
    grep -IlrZE --binary-files=without-match \
      -e "$secret_pattern" "$STAGE_ROOT/repos" 2>/dev/null || true
    grep -IlriZE --binary-files=without-match \
      -e "$literal_secret_pattern" "$STAGE_ROOT/repos" 2>/dev/null || true
  } | sort -zu
)

if ((${#flagged_files[@]})); then
  echo "Excluding files containing high-confidence credential patterns:"
  for file in "${flagged_files[@]}"; do
    case "$file" in
      "$STAGE_ROOT/repos/"*)
        echo "  ${file#"$STAGE_ROOT/repos/"}"
        rm -f -- "$file"
        ;;
      *)
        echo "Unsafe scanner result: $file" >&2
        exit 1
        ;;
    esac
  done
fi

find "$STAGE_ROOT/repos" -type d -empty -delete

compose=(
  docker compose
  --env-file "$AI_OS/.env"
  -f "$AI_OS/compose/base.yml"
  -f "$AI_OS/compose/runtime.yml"
  -f "$AI_OS/compose/memory.yml"
  -f "$AI_OS/compose/jobs.yml"
  -f "$AI_OS/compose/voice.yml"
  -f "$AI_OS/compose/gpu.yml"
)

cd "$AI_OS"
"${compose[@]}" stop librechat

if [[ -e "$BACKUP_ROOT" ]]; then
  remove_generated_tree "$BACKUP_ROOT"
fi

had_previous=false
if [[ -e "$PUBLISH_ROOT" ]]; then
  had_previous=true
  mkdir -p "$BACKUP_ROOT"
  rsync -a --delete "$PUBLISH_ROOT/" "$BACKUP_ROOT/"
else
  mkdir -p "$PUBLISH_ROOT"
fi

chmod -R u+w -- "$PUBLISH_ROOT"
rsync -a --delete "$STAGE_ROOT/repos/" "$PUBLISH_ROOT/"
chmod -R a+rX,a-w "$PUBLISH_ROOT"

if ! "${compose[@]}" up -d --force-recreate librechat; then
  echo "LibreChat recreation failed; restoring previous snapshot." >&2
  if [[ "$had_previous" == true ]]; then
    chmod -R u+w -- "$PUBLISH_ROOT"
    rsync -a --delete "$BACKUP_ROOT/" "$PUBLISH_ROOT/"
    chmod -R a+rX,a-w "$PUBLISH_ROOT"
  else
    remove_generated_tree "$PUBLISH_ROOT"
  fi

  "${compose[@]}" up -d --force-recreate librechat || true
  exit 1
fi

if [[ "$had_previous" == true && -e "$BACKUP_ROOT" ]]; then
  remove_generated_tree "$BACKUP_ROOT"
fi

echo
echo "=== PUBLISHED REPOSITORIES ==="
find "$PUBLISH_ROOT" -mindepth 1 -maxdepth 2 -type d -printf '%P\n' |
  sort | head -80

echo
echo "=== LIBRECHAT MOUNT ==="
docker inspect ai-librechat --format \
  '{{range .Mounts}}{{if eq .Destination "/mnt/mcp-readonly"}}{{.Source}} -> {{.Destination}} (RW={{.RW}}){{end}}{{end}}'

echo
echo "=== CONTAINER READ/WRITE CHECK ==="
docker exec ai-librechat sh -lc '
  set -eu
  test -d /mnt/mcp-readonly/repos/ai-os
  test -d /mnt/mcp-readonly/repos/blerdmh-lab

  ai_file="$(find /mnt/mcp-readonly/repos/ai-os -type f | head -1)"
  lab_file="$(find /mnt/mcp-readonly/repos/blerdmh-lab -type f | head -1)"

  test -n "$ai_file"
  test -n "$lab_file"
  wc -c < "$ai_file" >/dev/null
  wc -c < "$lab_file" >/dev/null

  if touch /mnt/mcp-readonly/repos/.write-test 2>/dev/null; then
    echo "ERROR: write unexpectedly succeeded"
    rm -f /mnt/mcp-readonly/repos/.write-test
    exit 1
  fi

  echo "READ_OK: ai-os"
  echo "READ_OK: blerdmh-lab"
  echo "WRITE_DENIED"
'
