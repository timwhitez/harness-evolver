#!/usr/bin/env bash
# Clean HarnessEvolver runtime artifacts, disposable caches, and HL-only Docker containers.
#
# Strictly preserves:
#   - All git-tracked files and .gitkeep placeholders
#   - .venv/, harness_evolver.egg-info/
#   - terminal-bench-tasks/, terminal-bench/
#   - .env, .env.local, config/local.yaml, config/local.yml, .codex/, .claude/settings.local.json
#   - trials/cache/verifier/ (unless --clean-cache)
#   - crates/hl-worker-core/target/ (unless --clean-rust-target)
#   - All Docker volumes and all non-HL Docker containers

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${HL_REPO_ROOT:-$SCRIPT_DIR}"
if [[ -z "$REPO_ROOT" || ! -d "$REPO_ROOT" ]]; then
  echo "[cleanup_hl] ERROR: repository root does not exist: ${REPO_ROOT:-<empty>}" >&2
  exit 2
fi
REPO_ROOT="$(cd "$REPO_ROOT" && pwd)"
if [[ "$REPO_ROOT" == "/" ]]; then
  echo "[cleanup_hl] ERROR: refusing to run cleanup with HL_REPO_ROOT=/" >&2
  exit 2
fi

DRY_RUN=0
CLEAN_CACHE=0
DOCKER_CONSERVATIVE=0
CLEAN_RUST_TARGET=0
SKIP_DOCKER=0

usage() {
  cat <<'EOF'
Usage: ./cleanup_hl.sh [OPTIONS]

Options:
  --dry-run                Preview all deletions and Docker cleanup commands without deleting
  --clean-cache            Also remove contents of trials/cache/verifier/
  --docker-conservative    Run scripts/docker_cleanup.py --mode conservative instead of containers
                           (prunes HL containers + dangling images + old build cache; never volumes)
  --clean-rust-target      Also remove crates/hl-worker-core/target/
  --skip-docker            Skip Docker cleanup step
  -h, --help               Show this help message and exit

Environment:
  HL_REPO_ROOT             Override repository root directory (defaults to script directory)
  HL_PYTHON                Override Python interpreter for scripts/docker_cleanup.py
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run|-n)
      DRY_RUN=1
      shift
      ;;
    --clean-cache)
      CLEAN_CACHE=1
      shift
      ;;
    --docker-conservative)
      DOCKER_CONSERVATIVE=1
      shift
      ;;
    --clean-rust-target)
      CLEAN_RUST_TARGET=1
      shift
      ;;
    --skip-docker)
      SKIP_DOCKER=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[cleanup_hl] ERROR: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

IS_GIT_REPO=0
if command -v git >/dev/null 2>&1 && git -C "$REPO_ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  IS_GIT_REPO=1
fi

is_git_tracked() {
  local rel_path="$1"
  [[ "$IS_GIT_REPO" -eq 1 ]] && git -C "$REPO_ROOT" ls-files --error-unmatch -- "$rel_path" >/dev/null 2>&1
}

remove_entry() {
  local target="$1"
  [[ -e "$target" || -L "$target" ]] || return 0
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] would remove: $target"
  else
    rm -rf -- "$target"
    echo "[cleanup_hl] removed: $target"
  fi
}

clean_dir_preserving_gitkeep() {
  local dir="$1"
  [[ -d "$dir" ]] || return 0

  # Delete all non-.gitkeep files and symlinks first
  local entry
  while IFS= read -r -d '' entry; do
    local rel_path="${entry#"$REPO_ROOT"/}"
    if is_git_tracked "$rel_path"; then
      echo "[cleanup_hl] preserving git-tracked file: $entry"
      continue
    fi
    remove_entry "$entry"
  done < <(find "$dir" -mindepth 1 \( -type f -o -type l \) ! -name '.gitkeep' -print0)

  # Remove remaining empty directories bottom-up (preserving $dir itself and any dir holding .gitkeep or git-tracked files)
  local sub
  while IFS= read -r -d '' sub; do
    if [[ "$DRY_RUN" -eq 1 ]]; then
      if [[ -z "$(find "$sub" -name '.gitkeep' -print -quit)" ]] && ! is_git_tracked "${sub#"$REPO_ROOT"/}"; then
        echo "[dry-run] would remove dir: $sub"
      fi
    else
      rmdir -- "$sub" 2>/dev/null || true
    fi
  done < <(find "$dir" -mindepth 1 -depth -type d -print0)
}

echo "[cleanup_hl] Target root: $REPO_ROOT (dry_run=$DRY_RUN)"

# 1. Clean jobs/* (preserving .gitkeep)
clean_dir_preserving_gitkeep "$REPO_ROOT/jobs"

# 2. Clean runtime directories under trials/ (preserving .gitkeep)
TRIAL_SUBDIRS=(
  runs
  summaries
  diffs
  analysis
  goals
  memory
  regressions
  submissions
  background_logs
  report_lint_scratch
)
for subdir in "${TRIAL_SUBDIRS[@]}"; do
  clean_dir_preserving_gitkeep "$REPO_ROOT/trials/$subdir"
done

# Optional: clean verifier dependency cache
if [[ "$CLEAN_CACHE" -eq 1 ]]; then
  clean_dir_preserving_gitkeep "$REPO_ROOT/trials/cache/verifier"
fi

# Recreate empty standard trials/{runs,summaries,diffs} directories in non-dry-run mode
if [[ "$DRY_RUN" -eq 0 ]]; then
  mkdir -p \
    "$REPO_ROOT/trials/runs" \
    "$REPO_ROOT/trials/summaries" \
    "$REPO_ROOT/trials/diffs"
else
  echo "[dry-run] would ensure directories exist: trials/{runs,summaries,diffs}"
fi

# 3. Clean disposable tool caches & untracked root scratch files
CACHE_PATHS=(
  .pytest_cache
  .mypy_cache
  .ruff_cache
  .coverage
  coverage.xml
  htmlcov
)
for rel in "${CACHE_PATHS[@]}"; do
  if [[ -e "$REPO_ROOT/$rel" || -L "$REPO_ROOT/$rel" ]]; then
    if is_git_tracked "$rel"; then
      echo "[cleanup_hl] preserving git-tracked path: $REPO_ROOT/$rel"
    else
      remove_entry "$REPO_ROOT/$rel"
    fi
  fi
done

# Top-level untracked *.log, *.tmp, *.bak, *.orig files only
shopt -s nullglob
for pattern in "$REPO_ROOT"/*.log "$REPO_ROOT"/*.tmp "$REPO_ROOT"/*.bak "$REPO_ROOT"/*.orig; do
  if [[ -f "$pattern" || -L "$pattern" ]]; then
    rel="${pattern#"$REPO_ROOT"/}"
    if is_git_tracked "$rel"; then
      echo "[cleanup_hl] preserving git-tracked file: $pattern"
    else
      remove_entry "$pattern"
    fi
  fi
done
shopt -u nullglob

# 4. Optional Rust build target cleanup
if [[ "$CLEAN_RUST_TARGET" -eq 1 ]]; then
  remove_entry "$REPO_ROOT/crates/hl-worker-core/target"
fi

# 5. Safe HL-only Docker cleanup (NEVER touches volumes or non-HL containers)
if [[ "$SKIP_DOCKER" -eq 0 ]]; then
  DOCKER_MODE="containers"
  if [[ "$DOCKER_CONSERVATIVE" -eq 1 ]]; then
    DOCKER_MODE="conservative"
  fi

  DOCKER_SCRIPT="$REPO_ROOT/scripts/docker_cleanup.py"
  if [[ ! -f "$DOCKER_SCRIPT" ]]; then
    DOCKER_SCRIPT="$SCRIPT_DIR/scripts/docker_cleanup.py"
  fi

  PYTHON_BIN=""
  if [[ -n "${HL_PYTHON:-}" && -x "$HL_PYTHON" ]]; then
    PYTHON_BIN="$HL_PYTHON"
  elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  fi

  if [[ -z "$PYTHON_BIN" || ! -f "$DOCKER_SCRIPT" ]]; then
    echo "[cleanup_hl] WARNING: skipping Docker cleanup (missing python or scripts/docker_cleanup.py)" >&2
  elif ! command -v docker >/dev/null 2>&1; then
    echo "[cleanup_hl] WARNING: skipping Docker cleanup (docker CLI not found)" >&2
  elif [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] running Docker cleanup preview: $PYTHON_BIN $DOCKER_SCRIPT --mode $DOCKER_MODE --dry-run"
    "$PYTHON_BIN" "$DOCKER_SCRIPT" --mode "$DOCKER_MODE" --dry-run
  else
    echo "[cleanup_hl] running Docker cleanup (mode=$DOCKER_MODE, volumes untouched)..."
    "$PYTHON_BIN" "$DOCKER_SCRIPT" --mode "$DOCKER_MODE" --execute
  fi
else
  echo "[cleanup_hl] skipping Docker cleanup (--skip-docker)"
fi

echo "[cleanup_hl] done."
