#!/usr/bin/env bash
# One-click launcher for HarnessEvolver HL campaigns.
#
# Modes:
#   ./run_hl.sh                   Unlimited rounds, tokens, and wall-clock time
#   ./run_hl.sh -i <N>            Run N rounds then stop cleanly
#   ./run_hl.sh -t <duration>     Run until duration (e.g. 30m, 2h, 1h30m, 3600) at round boundary
#   ./run_hl.sh -i <N> -t <dur>   Stop cleanly at whichever target is reached first
#
# Extra flags for scripts/run_campaign.py can be passed after `--`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${HL_REPO_ROOT:-$SCRIPT_DIR}"
if [[ ! -d "$REPO_ROOT" ]]; then
  echo "[run_hl] ERROR: repository root does not exist: $REPO_ROOT" >&2
  exit 2
fi
REPO_ROOT="$(cd "$REPO_ROOT" && pwd)"

ITERATIONS=""
ITERATIONS_SET=0
DURATION=""
DURATION_SET=0
TASKS_PER_ITER="${HL_TASKS_PER_ITERATION:-5}"
CONCURRENCY="${HL_CONCURRENCY:-1}"
CAMPAIGN_ID=""
DRY_RUN=0
CODEX_UPDATE=1
STRICT_PREFLIGHT=0
EXTRA_ARGS=()

MIN_FREE_DISK_GB="${HL_MIN_FREE_DISK_GB:-25}"
MAX_DISK_USED_PCT="${HL_MAX_DISK_USED_PCT:-92}"
MIN_MEM_AVAILABLE_GIB="${HL_MIN_MEM_AVAILABLE_GIB:-8}"
CONCURRENCY_2_MIN_MEM_GIB="${HL_CONCURRENCY_2_MIN_MEM_GIB:-16}"

usage() {
  cat <<'EOF'
Usage: ./run_hl.sh [OPTIONS] [-- <extra scripts/run_campaign.py args>]

Run modes:
  (default)                      Unlimited rounds, tokens, and wall-clock time
  -i, --iterations <N>           Stop cleanly after N completed rounds (0 = unlimited)
  -t, --duration <DUR>           Stop cleanly at round boundary once wall-clock duration
                                 is reached (e.g. 90s, 30m, 2h, 1h30m, 1d, 3600)

Options:
  -n, --tasks-per-iteration <K>  Tasks sampled per rotating round (default: ${HL_TASKS_PER_ITERATION:-5})
  -j, --concurrency <J>          Per-round Harbor task concurrency, hard-capped at <= 2
                                 (default: ${HL_CONCURRENCY:-1}; drops to 1 if MemAvailable < 16 GiB)
  --campaign-id <ID>             Campaign identifier (default: hl-YYYYMMDD-HHMMSS UTC)
  --dry-run                      Run preflight and emit run_campaign.py --dry-run JSON
  --no-codex-update              Disable outer Codex HL updater (--codex-update)
  --strict-preflight             Enforce all live-run preflight checks even with --dry-run
  -h, --help                     Show this help message and exit

Examples:
  ./run_hl.sh
  ./run_hl.sh -i 10 -n 3
  ./run_hl.sh -t 2h -j 2
  ./run_hl.sh --dry-run -i 5 -- --models-config config/models.yaml
EOF
}

log_info() {
  echo "[run_hl] $*" >&2
}

log_warn() {
  echo "[run_hl] WARNING: $*" >&2
}

log_err() {
  echo "[run_hl] ERROR: $*" >&2
}

is_nonneg_int() {
  [[ "$1" =~ ^[0-9]+$ ]]
}

is_pos_int() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

# Parse CLI options
while [[ $# -gt 0 ]]; do
  case "$1" in
    -i|--iterations)
      if [[ $# -lt 2 ]]; then
        log_err "missing value for $1"
        exit 2
      fi
      ITERATIONS="$2"
      ITERATIONS_SET=1
      shift 2
      ;;
    --iterations=*)
      ITERATIONS="${1#*=}"
      ITERATIONS_SET=1
      shift
      ;;
    -t|--duration)
      if [[ $# -lt 2 ]]; then
        log_err "missing value for $1"
        exit 2
      fi
      DURATION="$2"
      DURATION_SET=1
      shift 2
      ;;
    --duration=*)
      DURATION="${1#*=}"
      DURATION_SET=1
      shift
      ;;
    -n|--tasks-per-iteration|--random-count)
      if [[ $# -lt 2 ]]; then
        log_err "missing value for $1"
        exit 2
      fi
      TASKS_PER_ITER="$2"
      shift 2
      ;;
    --tasks-per-iteration=*|--random-count=*)
      TASKS_PER_ITER="${1#*=}"
      shift
      ;;
    -j|--concurrency)
      if [[ $# -lt 2 ]]; then
        log_err "missing value for $1"
        exit 2
      fi
      CONCURRENCY="$2"
      shift 2
      ;;
    --concurrency=*)
      CONCURRENCY="${1#*=}"
      shift
      ;;
    --campaign-id)
      if [[ $# -lt 2 ]]; then
        log_err "missing value for $1"
        exit 2
      fi
      CAMPAIGN_ID="$2"
      shift 2
      ;;
    --campaign-id=*)
      CAMPAIGN_ID="${1#*=}"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --no-codex-update)
      CODEX_UPDATE=0
      shift
      ;;
    --strict-preflight)
      STRICT_PREFLIGHT=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS=("$@")
      break
      ;;
    *)
      log_err "unknown option: $1 (pass extra run_campaign.py flags after '--')"
      usage >&2
      exit 2
      ;;
  esac
done

# Validate parsed options
if [[ "$ITERATIONS_SET" -eq 1 ]] && ! is_nonneg_int "$ITERATIONS"; then
  log_err "--iterations must be a non-negative integer (got '$ITERATIONS')"
  exit 2
fi

if [[ "$DURATION_SET" -eq 1 && "$DURATION" == -* ]]; then
  log_err "--duration must be non-negative (got '$DURATION')"
  exit 2
fi

if ! is_pos_int "$TASKS_PER_ITER"; then
  log_err "--tasks-per-iteration/-n must be a positive integer (got '$TASKS_PER_ITER')"
  exit 2
fi

if ! is_pos_int "$CONCURRENCY"; then
  log_err "--concurrency/-j must be a positive integer (got '$CONCURRENCY')"
  exit 2
fi

if (( CONCURRENCY > 2 )); then
  log_err "--concurrency/-j exceeds hard safety cap of 2 (got '$CONCURRENCY')"
  exit 2
fi

# Inspect EXTRA_ARGS so wrapper defaults never conflict with explicit overrides
extra_has_flag() {
  local target="$1"
  local arg
  for arg in "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"; do
    if [[ "$arg" == "$target" || "$arg" == "$target="* ]]; then
      return 0
    fi
  done
  return 1
}

HAS_EXPLICIT_TASK_SELECTOR=0
for selector in --task --tasks --task-file --task-index --task-indices --task-set --guard-convergence-eval --task-selection; do
  if extra_has_flag "$selector"; then
    HAS_EXPLICIT_TASK_SELECTOR=1
    break
  fi
done

HAS_ROTATION_OVERRIDE=0
if extra_has_flag --rotate-tasks-per-iteration || extra_has_flag --no-rotate-tasks-per-iteration; then
  HAS_ROTATION_OVERRIDE=1
fi

HAS_PATH_OVERRIDE=0
if extra_has_flag --path || extra_has_flag --dataset; then
  HAS_PATH_OVERRIDE=1
fi

HAS_ENV_FILE_OVERRIDE=0
if extra_has_flag --env-file; then
  HAS_ENV_FILE_OVERRIDE=1
fi

HAS_MODELS_CONFIG_OVERRIDE=0
if extra_has_flag --models-config; then
  HAS_MODELS_CONFIG_OVERRIDE=1
fi

HAS_CAMPAIGN_ID_OVERRIDE=0
if extra_has_flag --campaign-id; then
  HAS_CAMPAIGN_ID_OVERRIDE=1
fi

HAS_RANDOM_COUNT_OVERRIDE=0
if extra_has_flag --random-count || extra_has_flag --tasks-per-iteration; then
  HAS_RANDOM_COUNT_OVERRIDE=1
fi

if [[ -z "$CAMPAIGN_ID" ]]; then
  CAMPAIGN_ID="hl-$(date -u +%Y%m%d-%H%M%S)"
fi

# Resolve memory-path and campaign-id if overridden in EXTRA_ARGS for log placement
MEMORY_PATH_DIR="$REPO_ROOT/trials"
for ((idx = 0; idx < ${#EXTRA_ARGS[@]}; idx++)); do
  arg="${EXTRA_ARGS[$idx]}"
  if [[ "$arg" == "--memory-path" && $((idx + 1)) -lt ${#EXTRA_ARGS[@]} ]]; then
    MEMORY_PATH_DIR="${EXTRA_ARGS[$((idx + 1))]}"
  elif [[ "$arg" == --memory-path=* ]]; then
    MEMORY_PATH_DIR="${arg#--memory-path=}"
  elif [[ "$arg" == "--campaign-id" && $((idx + 1)) -lt ${#EXTRA_ARGS[@]} ]]; then
    CAMPAIGN_ID="${EXTRA_ARGS[$((idx + 1))]}"
  elif [[ "$arg" == --campaign-id=* ]]; then
    CAMPAIGN_ID="${arg#--campaign-id=}"
  fi
done

# Preflight: Disk space on /
check_disk_preflight() {
  local df_line avail_bytes used_pct_raw used_pct free_gib
  df_line="$(df -PB1 / | awk 'NR==2 {print $4, $5}')"
  avail_bytes="$(awk '{print $1}' <<<"$df_line")"
  used_pct_raw="$(awk '{print $2}' <<<"$df_line")"
  used_pct="${used_pct_raw%%%}"
  free_gib="$(awk -v b="$avail_bytes" 'BEGIN {printf "%.2f", b / (1024*1024*1024)}')"

  if awk -v free="$free_gib" -v min="$MIN_FREE_DISK_GB" 'BEGIN {exit !(free < min)}'; then
    log_err "root filesystem / has ${free_gib} GiB free (< ${MIN_FREE_DISK_GB} GiB required)"
    return 1
  fi
  if awk -v used="$used_pct" -v max="$MAX_DISK_USED_PCT" 'BEGIN {exit !(used > max)}'; then
    log_err "root filesystem / usage is ${used_pct}% (> ${MAX_DISK_USED_PCT}% maximum)"
    return 1
  fi
  log_info "Disk preflight OK: / free=${free_gib} GiB, used=${used_pct}%"
  return 0
}

# Preflight: Host memory (MemAvailable)
check_memory_preflight() {
  if [[ ! -r /proc/meminfo ]]; then
    log_warn "/proc/meminfo unavailable; skipping host MemAvailable check"
    return 0
  fi
  local mem_kb mem_gib
  mem_kb="$(awk '/^MemAvailable:/ {print $2; exit}' /proc/meminfo)"
  if [[ -z "$mem_kb" ]]; then
    log_warn "MemAvailable not found in /proc/meminfo; skipping memory check"
    return 0
  fi
  mem_gib="$(awk -v kb="$mem_kb" 'BEGIN {printf "%.2f", kb / (1024*1024)}')"

  if awk -v avail="$mem_gib" -v min="$MIN_MEM_AVAILABLE_GIB" 'BEGIN {exit !(avail < min)}'; then
    log_err "host MemAvailable is ${mem_gib} GiB (< ${MIN_MEM_AVAILABLE_GIB} GiB required)"
    return 1
  fi

  if (( CONCURRENCY > 1 )) && awk -v avail="$mem_gib" -v min2="$CONCURRENCY_2_MIN_MEM_GIB" 'BEGIN {exit !(avail < min2)}'; then
    log_warn "MemAvailable is ${mem_gib} GiB (< ${CONCURRENCY_2_MIN_MEM_GIB} GiB); auto-dropping concurrency from ${CONCURRENCY} to 1"
    CONCURRENCY=1
  fi
  log_info "Memory preflight OK: MemAvailable=${mem_gib} GiB, concurrency=${CONCURRENCY}"
  return 0
}

# Preflight: Required files & tools
STRICT_CHECKS=1
if [[ "$DRY_RUN" -eq 1 && "$STRICT_PREFLIGHT" -eq 0 ]]; then
  STRICT_CHECKS=0
fi

preflight_issue() {
  local msg="$1"
  if [[ "$STRICT_CHECKS" -eq 1 ]]; then
    log_err "$msg"
    return 1
  else
    log_warn "$msg (continuing because --dry-run is active)"
    return 0
  fi
}

check_disk_preflight
check_memory_preflight

# 1. Python / .venv
PYTHON_BIN=""
PYTHON_FROM_PATH=0
if [[ -n "${HL_PYTHON:-}" ]]; then
  if [[ -x "$HL_PYTHON" ]]; then
    PYTHON_BIN="$HL_PYTHON"
  else
    log_err "HL_PYTHON is not executable: $HL_PYTHON"
    exit 1
  fi
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
else
  preflight_issue "Missing virtualenv Python at $REPO_ROOT/.venv/bin/python"
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
    PYTHON_FROM_PATH=1
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
    PYTHON_FROM_PATH=1
  else
    log_err "No python interpreter found"
    exit 1
  fi
fi

# 2. Model config
if [[ "$HAS_MODELS_CONFIG_OVERRIDE" -eq 0 ]]; then
  if [[ -f "$REPO_ROOT/config/local.yaml" ]]; then
    log_info "Model config: using config/local.yaml"
  elif [[ -f "$REPO_ROOT/config/models.yaml" ]]; then
    log_info "Model config: config/local.yaml not present; using config/models.yaml"
  else
    log_err "Missing model config: neither config/local.yaml nor config/models.yaml found"
    exit 1
  fi
fi

# 3. Tasks checkout
DEFAULT_TASKS_PATH="terminal-bench-tasks/terminal-bench"
if [[ "$HAS_PATH_OVERRIDE" -eq 0 && ! -d "$REPO_ROOT/$DEFAULT_TASKS_PATH" ]]; then
  preflight_issue "Missing TerminalBench tasks directory at $REPO_ROOT/$DEFAULT_TASKS_PATH"
fi

# 4. Local credentials file (never print secret values)
ENV_FILE_ARG=()
if [[ "$HAS_ENV_FILE_OVERRIDE" -eq 0 ]]; then
  if [[ -f "$REPO_ROOT/.env.local" ]]; then
    ENV_FILE_ARG=(--env-file "$REPO_ROOT/.env.local")
  else
    preflight_issue "Missing $REPO_ROOT/.env.local (pass --env-file or create .env.local)"
  fi
fi

# 5. Codex CLI and teacher config
if [[ "$CODEX_UPDATE" -eq 1 ]]; then
  if ! command -v codex >/dev/null 2>&1; then
    preflight_issue "Missing 'codex' CLI in PATH (required for --codex-update)"
  fi
  if [[ ! -f "$REPO_ROOT/.codex/teacher-home/config.toml" ]]; then
    if [[ "$STRICT_PREFLIGHT" -eq 1 ]]; then
      log_err "Missing $REPO_ROOT/.codex/teacher-home/config.toml"
      exit 1
    else
      log_warn "Optional Codex teacher config $REPO_ROOT/.codex/teacher-home/config.toml not found"
    fi
  fi
fi

# 6. Harbor CLI
HARBOR_BIN=""
HARBOR_FROM_PATH=0
if [[ -x "$REPO_ROOT/.venv/bin/harbor" ]]; then
  HARBOR_BIN="$REPO_ROOT/.venv/bin/harbor"
elif command -v harbor >/dev/null 2>&1; then
  HARBOR_BIN="$(command -v harbor)"
  HARBOR_FROM_PATH=1
else
  preflight_issue "Missing 'harbor' CLI (.venv/bin/harbor or PATH)"
fi

# Ensure child processes (HarborRunner, regression_check.py pytest, etc.) resolve .venv/bin
prepend_path_dir() {
  local dir="$1"
  local force_front="${2:-1}"
  [[ -n "$dir" && -d "$dir" ]] || return 0
  dir="$(cd "$dir" && pwd)"
  if [[ "$force_front" -eq 0 ]]; then
    case ":${PATH:-}:" in
      *":$dir:"*) return 0 ;;
    esac
  fi
  if [[ "${PATH:-}" != "$dir" && "${PATH:-}" != "$dir:"* ]]; then
    PATH="$dir${PATH:+:$PATH}"
  fi
}

PYTHON_BIN_DIR="$(cd "$(dirname "$PYTHON_BIN")" && pwd)"
HARBOR_BIN_DIR=""
if [[ -n "$HARBOR_BIN" ]]; then
  HARBOR_BIN_DIR="$(cd "$(dirname "$HARBOR_BIN")" && pwd)"
fi
if [[ -n "$HARBOR_BIN_DIR" && "$HARBOR_BIN_DIR" != "$PYTHON_BIN_DIR" ]]; then
  if [[ "$HARBOR_FROM_PATH" -eq 1 ]]; then
    prepend_path_dir "$HARBOR_BIN_DIR" 0
  else
    prepend_path_dir "$HARBOR_BIN_DIR" 1
  fi
fi
if [[ "$PYTHON_FROM_PATH" -eq 1 ]]; then
  prepend_path_dir "$PYTHON_BIN_DIR" 0
else
  prepend_path_dir "$PYTHON_BIN_DIR" 1
fi
export PATH

# 7. Docker daemon
if ! command -v docker >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
  preflight_issue "Docker daemon is not reachable"
fi

# Bounded build/test parallelism for nested Codex validation.
# Do not auto-export HL_WORKER_RUST_BIN: leaving it unset allows
# HLAgent._rust_worker_command() to use its content-addressed release cache
# and rebuild automatically when Codex edits Rust Worker sources, while still
# honoring any caller-exported HL_WORKER_RUST_BIN.
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
export RUST_TEST_THREADS="${RUST_TEST_THREADS:-4}"
export PYTHONUNBUFFERED=1

# Assemble scripts/run_campaign.py command
CMD=(
  "$PYTHON_BIN"
  -u
  "$REPO_ROOT/scripts/run_campaign.py"
)

if [[ "$HAS_CAMPAIGN_ID_OVERRIDE" -eq 0 ]]; then
  CMD+=(--campaign-id "$CAMPAIGN_ID")
fi

if [[ "$HAS_PATH_OVERRIDE" -eq 0 ]]; then
  CMD+=(--path "$DEFAULT_TASKS_PATH")
fi

if [[ "$HAS_EXPLICIT_TASK_SELECTOR" -eq 0 ]]; then
  CMD+=(--task-selection random)
fi

if [[ "$HAS_EXPLICIT_TASK_SELECTOR" -eq 0 && "$HAS_ROTATION_OVERRIDE" -eq 0 ]]; then
  CMD+=(--rotate-tasks-per-iteration)
fi

if [[ "$HAS_RANDOM_COUNT_OVERRIDE" -eq 0 ]]; then
  CMD+=(--random-count "$TASKS_PER_ITER")
fi

CMD+=(
  --round-task-concurrency "$CONCURRENCY"
  --regression-lane auto
  --regression-task-concurrency 1
  --mission-debug
  --yes
  --docker-cleanup-between-rounds
  --min-free-disk-gb "$MIN_FREE_DISK_GB"
  --goal-token-budget 0
  --goal-wall-time-budget-seconds 0
  --disable-patience
)

if [[ "$CODEX_UPDATE" -eq 1 ]]; then
  CMD+=(--codex-update)
fi

# Mode arguments
if [[ "$ITERATIONS_SET" -eq 1 && "$DURATION_SET" -eq 1 ]]; then
  CMD+=(--iterations "$ITERATIONS" --duration "$DURATION")
elif [[ "$ITERATIONS_SET" -eq 1 ]]; then
  CMD+=(--iterations "$ITERATIONS")
elif [[ "$DURATION_SET" -eq 1 ]]; then
  CMD+=(--duration "$DURATION" --iterations 0)
else
  CMD+=(--iterations 0)
fi

if [[ ${#ENV_FILE_ARG[@]} -gt 0 ]]; then
  CMD+=("${ENV_FILE_ARG[@]}")
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  CMD+=(--dry-run)
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

cd "$REPO_ROOT"

if [[ "$DRY_RUN" -eq 1 ]]; then
  log_info "Executing dry-run campaign preview..."
  exec "${CMD[@]}"
fi

RUN_STARTED=0
CHILD_PID=""
TEE_PID=""
LOG_FIFO_DIR=""
SIGNAL_TRAPPED=0

cleanup_on_exit() {
  local exit_code=$?
  set +e
  trap - INT TERM EXIT
  exec 3>&- 2>/dev/null || true
  if [[ -n "${CHILD_PID:-}" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    while kill -0 "$CHILD_PID" 2>/dev/null; do
      wait "$CHILD_PID" 2>/dev/null || break
    done
  fi
  if [[ -n "${TEE_PID:-}" ]]; then
    wait "$TEE_PID" 2>/dev/null || true
  fi
  if [[ -n "${LOG_FIFO_DIR:-}" && -d "$LOG_FIFO_DIR" ]]; then
    rm -rf -- "$LOG_FIFO_DIR" 2>/dev/null || true
  fi
  if [[ "$RUN_STARTED" -eq 1 && -n "${PYTHON_BIN:-}" && -f "$REPO_ROOT/scripts/docker_cleanup.py" ]]; then
    log_info "Running post-exit HL-only Docker container cleanup..."
    "$PYTHON_BIN" -u "$REPO_ROOT/scripts/docker_cleanup.py" --mode containers --execute >&2 || true
  fi
  exit "$exit_code"
}
trap cleanup_on_exit EXIT

LOG_DIR="${HL_LOG_DIR:-$MEMORY_PATH_DIR/background_logs}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${CAMPAIGN_ID}.log"
log_info "Logging campaign output to $LOG_FILE"

LOG_FIFO_DIR="$(mktemp -d "${TMPDIR:-/tmp}/run_hl_fifo.XXXXXX")"
LOG_FIFO="$LOG_FIFO_DIR/campaign.fifo"
mkfifo "$LOG_FIFO"

# Isolate tee from INT/TERM so the log pipe stays open while run_campaign.py
# flushes state and writes its final JSON report on shutdown.
(trap '' INT TERM; exec tee -i -a "$LOG_FILE" <"$LOG_FIFO") &
TEE_PID=$!
exec 3>"$LOG_FIFO"

forward_signal() {
  local sig_name="$1"
  local sig_num="$2"
  SIGNAL_TRAPPED=1
  if [[ -n "${CHILD_PID:-}" ]]; then
    kill "-$sig_name" "$CHILD_PID" 2>/dev/null || true
  else
    exit $((128 + sig_num))
  fi
}
trap 'forward_signal INT 2' INT
trap 'forward_signal TERM 15' TERM

# Launch run_campaign.py in its own process group so background execution
# preserves default SIGINT disposition and process-group signals (Ctrl-C /
# kill -TERM -pgid) are delivered to run_hl.sh once and forwarded cleanly once.
set -m
"${CMD[@]}" </dev/null >&3 2>&3 3>&- &
CHILD_PID=$!
RUN_STARTED=1
set +m
exec 3>&-

set +e
CAMPAIGN_EXIT=0
while true; do
  SIGNAL_TRAPPED=0
  wait "$CHILD_PID"
  CAMPAIGN_EXIT=$?
  if [[ "$SIGNAL_TRAPPED" -eq 1 ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    continue
  fi
  break
done
CHILD_PID=""
wait "$TEE_PID" 2>/dev/null || true
TEE_PID=""
set -e

exit "$CAMPAIGN_EXIT"
