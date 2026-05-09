---
description: Find candidates for archive/ and move them. Dry-run by default; pass --apply to commit moves.
argument-hint: [--apply]
allowed-tools: Read, Bash(ls:*), Bash(mv:*), Bash(mkdir:*), Bash(git:*), Bash(find:*)
---

Find stale files at the repo root or in `scripts/` and move them to `archive/`. Argument: `$ARGUMENTS`.

Default mode is **dry-run**. Apply moves only if `$ARGUMENTS` contains the literal token `--apply`.

## Candidate patterns (root + scripts/)

- Backups: `*.bak`, `*.bak.*`, `*.legacy.*`, `*.DISABLED.*`, `*.save`, `*.ORIGINAL`, `*.PRE_*.bak`
- Stale fix-ups: `fix-*.sh`, `force-*.sh`, `quarantine-*.sh`, `phase[1-9]*-*.sh` (KEEP: `test-*.sh`, `nim-*.sh`, `setup_*.sh`, `wait-*.sh`)
- Compose variants: `compose*.bak*`, `docker-compose.*.bak*`, `docker-compose.*.legacy.*`, `composebackup_*.yml`, `*.DISABLED.*`
- NTFS metadata: `*Zone.Identifier`
- Old snapshots: `_backups_*/`, `.bootstrap_backups/`, `*.zip` (root only)

## Steps

1. **Find candidates** — list each by category with size + mtime.
2. **Print summary** — count per category, total size.
3. **If `--apply`**:
   - Determine archive subdir per category: `compose-variants/`, `scripts-stale/`, `backups-snapshots/`, `misc/`
   - For each file: `git mv` if tracked, `mv` if untracked
   - After moves, verify `docker compose config -q` exits 0
   - Print `git status --short` (don't commit; user reviews first)
4. **If dry-run**:
   - Print the move plan but do nothing
   - Tell the user: "Run `/aios-archive-cruft --apply` to execute."

## Refuse to move

- Anything inside `data/`, `hf-cache/`, `models/`, `secrets/`, `.git/` (gitignored or sacred)
- Files modified in the last 24 hours (probably in-progress)
- The literal `docker-compose.yml` (active stack)
- The literal `nginx.conf` (active proxy)
- Files inside `archive/` (already archived)

## Don't

- Don't delete anything. Always move.
- Don't commit.
- Don't move a file whose path you can't quote back to the user verbatim.
