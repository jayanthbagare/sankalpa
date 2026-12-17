# Shared helpers for the Sankalpa drive-mode tests. Source it; do not run it.
#
# Every test writes everything it prints, plus the raw output of each command,
# to state/tests/<test-name>.log, so a failure can be read afterwards.

PROJECT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
CLIENT="${FREEFALL_LINUX:-$PROJECT_DIR/freefall/clients/target/release/freefall-linux}"
TEST_NAME="$(basename "$0" .sh)"
LOG_DIR="$PROJECT_DIR/state/tests"
LOG="$LOG_DIR/$TEST_NAME.log"
PASSED=0
FAILED=0

mkdir -p "$LOG_DIR"
: >"$LOG"

say() { printf '%b\n' "$*" | tee -a "$LOG"; }
note() { printf '%s\n' "$*" >>"$LOG"; }
pass() { PASSED=$((PASSED + 1)); say "  \033[1;32mPASS\033[0m  $*"; }
fail() { FAILED=$((FAILED + 1)); say "  \033[1;31mFAIL\033[0m  $*"; }

# The pointer's place in global points: "X Y".
cursor() { hyprctl cursorpos | tr -d ',' ; }

# The focused monitor's logical rectangle: "X Y W H".
monitor_rect() {
  hyprctl monitors -j | jq -r '
    (map(select(.focused))[0] // .[0])
    | "\(.x) \(.y) \((.width / .scale) | floor) \((.height / .scale) | floor)"'
}

# Run the client's input-test; its output goes to the log and to $OUT.
input_test() {
  note "\$ freefall-linux input-test $*"
  OUT="$("$CLIENT" input-test "$@" 2>&1)"
  local status=$?
  note "$OUT"
  note "exit=$status"
  return $status
}

countdown() {
  local n
  for n in 3 2 1; do
    printf '\r  starting in %s... ' "$n"
    sleep 1
  done
  printf '\r                      \r'
}

preflight() {
  note "test: $TEST_NAME"
  note "date: $(date --iso-8601=seconds)"
  note "client: $CLIENT"
  note "hyprland: $(hyprctl version 2>/dev/null | head -n 1)"
  note "monitors: $(hyprctl monitors -j 2>/dev/null | jq -c '[.[] | {name, x, y, width, height, scale, focused}]')"
  if [[ ! -x "$CLIENT" ]]; then
    fail "the client is not built: $CLIENT"
    say "  build it:  cargo build --release --features pipewire -p freefall-linux --manifest-path $PROJECT_DIR/freefall/clients/Cargo.toml"
    finish
  fi
}

finish() {
  say ""
  if (( FAILED == 0 && PASSED > 0 )); then
    say "\033[1;32m$TEST_NAME: PASSED\033[0m ($PASSED checks)"
    note "result: PASSED"
    exit 0
  fi
  say "\033[1;31m$TEST_NAME: FAILED\033[0m ($FAILED failed, $PASSED passed)"
  say "log: $LOG"
  note "result: FAILED"
  exit 1
}
