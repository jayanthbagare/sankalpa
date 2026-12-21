#!/usr/bin/env bash
# Sankalpa soak test: every part, over and over, with timings.
#
#   tests/soak.sh                 three hours
#   SOAK_SECONDS=300 tests/soak.sh
#
# Results, one JSON object per line: state/soak/<start time>/results.jsonl
#   {"t": "...", "cycle": 3, "test": "stt.short", "ok": true, "ms": 312, ...}
# Everything the commands print: state/soak/<start time>/soak.log
# `tests/soak.sh --report [DIR]` prints count, failures and timing per test.
#
# What a cycle does:
#   unit      cargo test (rs/), the tracker daemon's Python tests; the fork's
#             client tests every SOAK_FORK_EVERY cycles
#   cli       route (several requests), history, track --status: start-up time
#   stt       the listener's ears on two recordings: time and the words heard
#   gui       toast and overlay: time until the layer is on screen
#   tracker   every SOAK_TRACK_EVERY cycles: track for 12 s, boxes per second
#   guide     every SOAK_GUIDE_S seconds: one real request to the model
#             (a question, then a drawing, in turn). These cost API credit.
#   health    listener and tracker memory and CPU, load, free memory
#
# It keeps out of the way: no drive mode (SOAK_DRIVE=1 opens example.com each
# guide turn), no Allow/Deny dialog (it takes the keyboard; SOAK_CONFIRM=1),
# and the tracker and guide steps are skipped while a request of yours runs.

set -u
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

PROJECT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
S="$PROJECT_DIR/rs/target/release/sankalpa"
SOAK_ROOT="$PROJECT_DIR/state/soak"

if [[ "${1:-}" == "--report" ]]; then
  dir="${2:-$(ls -d "$SOAK_ROOT"/2* 2>/dev/null | tail -1)}"
  [[ -f "$dir/results.jsonl" ]] || { echo "no results in ${dir:-$SOAK_ROOT}"; exit 1; }
  echo "$dir"
  jq -rs '
    def pct(p): sort | .[((length - 1) * p | floor)];
    group_by(.test)[] | {test: .[0].test, n: length, failed: (map(select(.ok | not)) | length),
      ms: (map(.ms // empty))} |
    [.test, .n, .failed, (.ms | if length > 0 then (add / length | floor) else "-" end),
     (.ms | if length > 0 then pct(0.5) else "-" end), (.ms | if length > 0 then pct(0.95) else "-" end),
     (.ms | if length > 0 then max else "-" end)] | @tsv' "$dir/results.jsonl" |
    { printf 'test\tn\tfailed\tmean_ms\tp50_ms\tp95_ms\tmax_ms\n'; cat; } | column -t -s $'\t'
  exit 0
fi

SOAK_SECONDS="${SOAK_SECONDS:-10800}"
SOAK_GUIDE_S="${SOAK_GUIDE_S:-600}"
SOAK_TRACK_EVERY="${SOAK_TRACK_EVERY:-3}"
SOAK_FORK_EVERY="${SOAK_FORK_EVERY:-20}"
SOAK_PAUSE_S="${SOAK_PAUSE_S:-20}"

OUT="$SOAK_ROOT/$(date +%Y%m%d-%H%M%S)"
DATA="$SOAK_ROOT/data"
RESULTS="$OUT/results.jsonl"
LOG="$OUT/soak.log"
mkdir -p "$OUT" "$DATA"
CYCLE=0

now_ms() { echo $(( $(date +%s%N) / 1000000 )); }
log() { printf '[%s] %s\n' "$(date +%T)" "$*" >>"$LOG"; }

# record TEST OK MS [EXTRA_JSON]
record() {
  local extra="${4:-{\}}"
  jq -cn --arg t "$(date -Iseconds)" --argjson cycle "$CYCLE" --arg test "$1" --argjson ok "$2" \
    --argjson ms "${3:-null}" --argjson extra "$extra" \
    '{t: $t, cycle: $cycle, test: $test, ok: $ok, ms: $ms} + $extra' >>"$RESULTS" ||
    echo "{\"test\":\"$1\",\"ok\":false,\"note\":\"bad record\"}" >>"$RESULTS"
}

# timed TEST SECONDS COMMAND...: run it, record how long it took and whether
# it succeeded; its output is in $OUTPUT and in the log.
timed() {
  local name="$1" limit="$2" start status
  shift 2
  start=$(now_ms)
  OUTPUT="$(timeout "$limit" "$@" 2>&1)"
  status=$?
  MS=$(( $(now_ms) - start ))
  log "\$ $* -> exit $status in ${MS}ms"
  printf '%s\n' "$OUTPUT" | tail -40 >>"$LOG"
  if [[ $status -eq 0 ]]; then record "$name" true "$MS"; else record "$name" false "$MS" "{\"exit\": $status}"; fi
  return $status
}

# Milliseconds until a layer named NAMESPACE is on screen (-1: not in 5 s).
layer_ms() {
  local start
  start=$(now_ms)
  while (( $(now_ms) - start < 5000 )); do
    if hyprctl layers 2>/dev/null | grep -q "namespace: $1,"; then
      echo $(( $(now_ms) - start ))
      return 0
    fi
    sleep 0.02
  done
  echo -1
  return 1
}

# True while a request of the user's (or a soak step) holds Freefall.
busy() { pgrep -x freefall-linux >/dev/null || pgrep -f "sankalpa run " >/dev/null; }

# ------------------------------------------------------------------ steps

step_unit() {
  timed unit.rust 300 cargo test --release --manifest-path "$PROJECT_DIR/rs/Cargo.toml"
  timed unit.tracker 60 python3 "$PROJECT_DIR/tests/test_tracker.py"
  if (( CYCLE % SOAK_FORK_EVERY == 1 )); then
    (cd "$PROJECT_DIR/freefall/clients" &&
      timed unit.fork 900 cargo test --release --features pipewire -p freefall-linux -p freefall-client-core)
  fi
}

step_cli() {
  local text want got
  while IFS='|' read -r text want; do
    timed cli.route 10 "$S" route "$text"
    got="$OUTPUT"
    if [[ "$got" != "$want"* ]]; then
      record cli.route.answer false null "$(jq -cn --arg text "$text" --arg want "$want" --arg got "$got" '{text: $text, want: $want, got: $got}')"
    fi
  done <<'EOF'
open Firefox|drive
What time is it?|guide
Draw a box around the clock|guide
track the blue pen|track Track(["blue pen"])
If there's a cup in the video, follow it|track Track(["cup"])
stop tracking|track Stop
follow up on the email|
EOF
  timed cli.history 10 "$S" history --json
  timed cli.track_status 10 "$S" track --status
}

step_stt() {
  local file name heard ms
  for name in short long; do
    file="$DATA/$name.wav"
    [[ -f "$file" ]] || continue
    timed "stt.$name.total" 120 "$S" listen --file "$file"
    heard="$OUTPUT"
    # "4.3s of audio, 326ms: "..." -> ..." : the transcription alone.
    ms="$(printf '%s' "$heard" | grep -o '[0-9]*ms' | head -1 | tr -d 'ms')"
    if [[ "$heard" == *"fellow Americans"* && -n "$ms" ]]; then
      record "stt.$name" true "$ms"
    else
      record "stt.$name" false "${ms:-null}" "$(jq -cn --arg heard "$heard" '{heard: $heard}')"
    fi
  done
}

step_gui() {
  local ms
  "$S" toast --title "Soak test" --duration 1.5 "cycle $CYCLE" >>"$LOG" 2>&1 &
  ms=$(layer_ms sankalpa-toast)
  if (( ms >= 0 )); then record gui.toast true "$ms"; else record gui.toast false null; fi
  wait

  # A tracker box in the corner; the overlay ends 1.5 s after the last line.
  { echo '{"shape":"tracks","boxes":[{"x":40,"y":80,"w":160,"h":90,"label":"soak"}]}'; sleep 1.2; } |
    "$S" overlay >>"$LOG" 2>&1 &
  ms=$(layer_ms sankalpa-overlay)
  if (( ms >= 0 )); then record gui.overlay true "$ms"; else record gui.overlay false null; fi
  wait

  if [[ "${SOAK_CONFIRM:-0}" == 1 ]]; then
    local start status
    start=$(now_ms)
    timeout 20 "$S" confirm "Soak test: closes by itself, do not answer" 5 >>"$LOG" 2>&1
    status=$?
    # Unanswered, it must say no (exit 1) after its 5 seconds.
    if [[ $status -eq 1 ]]; then record gui.confirm true $(( $(now_ms) - start )); else record gui.confirm false null "{\"exit\": $status}"; fi
  fi
}

step_tracker() {
  (( CYCLE % SOAK_TRACK_EVERY == 0 )) || return 0
  local status tracking fps found start ms
  status="$("$S" track --status 2>/dev/null)"
  tracking="$(printf '%s' "$status" | jq -r '.tracking | length' 2>/dev/null || echo 0)"
  if [[ "$tracking" != 0 ]] || busy; then
    record tracker.skipped true null '{"why": "in use"}'
    return 0
  fi
  start=$(now_ms)
  timed tracker.start 240 "$S" track person || return 0
  sleep 12
  status="$("$S" track --status 2>/dev/null)"
  fps="$(printf '%s' "$status" | jq -r '.fps // 0' 2>/dev/null || echo 0)"
  found="$(printf '%s' "$status" | jq -r '.found // 0' 2>/dev/null || echo 0)"
  record tracker.rate true null "$(jq -cn --argjson fps "${fps:-0}" --argjson found "${found:-0}" '{fps: $fps, found: $found}')"
  timed tracker.stop 20 "$S" track --stop
  tail -4 "$PROJECT_DIR/state/tracker.log" >>"$LOG" 2>/dev/null
}

NEXT_GUIDE=0
GUIDE_TURN=0
step_guide() {
  (( $(date +%s) >= NEXT_GUIDE )) || return 0
  if busy; then
    record guide.skipped true null '{"why": "in use"}'
    return 0
  fi
  NEXT_GUIDE=$(( $(date +%s) + SOAK_GUIDE_S ))
  GUIDE_TURN=$(( GUIDE_TURN + 1 ))
  local text name say commands
  if (( GUIDE_TURN % 2 == 1 )); then
    name=guide.question text="What time does the clock in the top bar show? Answer in one short sentence."
  else
    name=guide.draw text="Draw a box around the clock in the top bar."
  fi
  SANKALPA_SOURCE=soak timed "$name" 150 "$S" run --mode guide --text "$text"
  say="$(printf '%s' "$OUTPUT" | grep -m1 '^say: ' | cut -c6-200)"
  commands="$(printf '%s' "$OUTPUT" | grep -c ' ok=true')"
  record "$name.result" "$([[ -n "$say" ]] && echo true || echo false)" null \
    "$(jq -cn --arg say "$say" --argjson commands "${commands:-0}" \
      --argjson failed "$(printf '%s' "$OUTPUT" | grep -c ' ok=false')" '{say: $say, commands: $commands, failed: $failed}')"
  if [[ "${SOAK_DRIVE:-0}" == 1 ]] && ! busy; then
    SANKALPA_SOURCE=soak timed drive.open 150 "$S" run --mode drive --text "Open the web page https://example.com"
  fi
}

# RSS (KiB) and CPU seconds of a process: "RSS CPU".
proc_use() {
  local pid="$1"
  [[ -n "$pid" && -r "/proc/$pid/stat" ]] || { echo "0 0"; return; }
  local rss ticks
  rss="$(awk '/VmRSS/ {print $2}' "/proc/$pid/status" 2>/dev/null)"
  ticks="$(awk '{print $14 + $15}' "/proc/$pid/stat" 2>/dev/null)"
  echo "${rss:-0} $(( ${ticks:-0} / $(getconf CLK_TCK) ))"
}

step_health() {
  local active lpid tpid l t load free heard errors
  active="$(systemctl --user is-active freefall-listener.service 2>/dev/null)"
  lpid="$(systemctl --user show -p MainPID --value freefall-listener.service 2>/dev/null)"
  tpid="$(pgrep -f 'tracker.py --daemon' | head -1)"
  read -r -a l <<<"$(proc_use "$lpid")"
  read -r -a t <<<"$(proc_use "$tpid")"
  load="$(cut -d' ' -f1 /proc/loadavg)"
  free="$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)"
  heard="$(journalctl --user -u freefall-listener.service --since "$SOAK_SINCE" --no-pager -o cat 2>/dev/null | grep -c 'heard ')"
  errors="$(journalctl --user -u freefall-listener.service --since "$SOAK_SINCE" --no-pager -o cat 2>/dev/null | grep -ci 'error\|failed\|panicked')"
  record health "$([[ "$active" == active ]] && echo true || echo false)" null \
    "$(jq -cn --arg listener "$active" --argjson lrss "${l[0]}" --argjson lcpu "${l[1]}" --argjson trss "${t[0]}" \
      --argjson tcpu "${t[1]}" --argjson load "$load" --argjson free_mb "$free" --argjson heard "$heard" \
      --argjson errors "$errors" \
      '{listener: $listener, listener_rss_kb: $lrss, listener_cpu_s: $lcpu, tracker_rss_kb: $trss,
        tracker_cpu_s: $tcpu, load1: $load, mem_available_mb: $free_mb, listener_heard: $heard,
        listener_errors: $errors}')"
}

# ------------------------------------------------------------------ the loop

SOAK_SINCE="$(date '+%Y-%m-%d %H:%M:%S')"
END=$(( $(date +%s) + SOAK_SECONDS ))
trap 'log "stopped by a signal"; "$S" track --status >/dev/null 2>&1; exit 130' INT TERM

# The recordings the speech test listens to (a public-domain speech sample).
if [[ ! -f "$DATA/long.wav" ]]; then
  curl -fsSL -o "$DATA/long.wav" https://github.com/ggerganov/whisper.cpp/raw/master/samples/jfk.wav || rm -f "$DATA/long.wav"
fi
if [[ -f "$DATA/long.wav" && ! -f "$DATA/short.wav" ]]; then
  ffmpeg -loglevel error -y -i "$DATA/long.wav" -t 3.4 -ar 16000 -ac 1 "$DATA/short.wav" || rm -f "$DATA/short.wav"
fi

log "soak for ${SOAK_SECONDS}s -> $OUT ($(git -C "$PROJECT_DIR" rev-parse --short HEAD), $(uname -r))"
echo "$OUT"
while (( $(date +%s) < END )); do
  CYCLE=$(( CYCLE + 1 ))
  log "===== cycle $CYCLE"
  step_unit
  step_cli
  step_stt
  step_gui
  step_tracker
  step_guide
  step_health
  sleep "$SOAK_PAUSE_S"
done
log "done: $CYCLE cycles"
"$0" --report "$OUT" >"$OUT/report.txt" 2>&1
