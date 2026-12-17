#!/usr/bin/env bash
# Test 1: Sankalpa can move the pointer.
#
# No model and no brain: the Freefall client's drive-mode input backend glides
# the pointer to five places on the focused monitor, and Hyprland is asked
# where the pointer ended up each time.
#
# What you do: run it, then keep your hands OFF the mouse and keyboard for
# about eight seconds and watch the pointer. (Touching them stops the glide;
# that is test 4, not this one.)

source "$(dirname "$(readlink -f "$0")")/lib.sh"
preflight

read -r MX MY MW MH <<<"$(monitor_rect)"
say "\033[1mTest 1: pointer movement\033[0m (monitor ${MW}x${MH} at ${MX},${MY})"
say "  Hands off the mouse and keyboard. Watch the pointer visit:"
say "  centre, top-left, top-right, bottom-right, bottom-left."
countdown

# name, x and y as fractions of the monitor
TARGETS=(
  "centre 0.50 0.50"
  "top-left 0.25 0.25"
  "top-right 0.75 0.25"
  "bottom-right 0.75 0.75"
  "bottom-left 0.25 0.75"
)

for target in "${TARGETS[@]}"; do
  read -r name fx fy <<<"$target"
  tx=$(awk -v o="$MX" -v s="$MW" -v f="$fx" 'BEGIN { printf "%d", o + s * f }')
  ty=$(awk -v o="$MY" -v s="$MH" -v f="$fy" 'BEGIN { printf "%d", o + s * f }')
  read -r cx cy <<<"$(cursor)"
  if ! input_test glide "$tx" "$ty" 700 --from "$cx" "$cy"; then
    if [[ "$OUT" == *"interrupted by the user"* ]]; then
      fail "$name: your mouse or keyboard interrupted the glide (keep hands off and run it again)"
    else
      fail "$name: $(tail -n 1 <<<"$OUT")"
    fi
    continue
  fi
  sleep 0.15
  read -r ax ay <<<"$(cursor)"
  dx=$(( ax - tx )); dy=$(( ay - ty ))
  note "target=$tx,$ty actual=$ax,$ay"
  if (( ${dx#-} <= 2 && ${dy#-} <= 2 )); then
    pass "$name: pointer at $ax,$ay (asked for $tx,$ty)"
  else
    fail "$name: pointer at $ax,$ay, asked for $tx,$ty"
  fi
  sleep 0.4
done

finish
