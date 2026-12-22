#!/bin/bash

# Ground takeover: no finger DXL. Rope stays attached as a catch throughout.
set -euo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
P=python3
M=RL.owned_process
export THEMIS_HOMING_LOG=1  # Existing drivers read zero offsets once before main_loop.
$P -m "$M" check-gamepad
$P -m RL.entry --check --profile test
$P -m "$M" clear-estop
$P -m "$M" preflight-no-fingers
$P -m "$M" claim "$$" "$(basename "$0")"
screen_name="themis_rl_$$"
cleanup() {
  result=$?
  trap - EXIT INT TERM
  if [ "$result" -ne 0 ]; then
    $P -m "$M" stop-initialization || true
    echo 'Interrupted/failure: gantry must carry robot; PRESS PHYSICAL E-STOP.' >&2
    while true; do read -r -p 'Lift feet clear, rope carries weight, press physical E-STOP; type e and ENTER to stop this session: ' answer </dev/tty || return; [ "$answer" = e ] && break; done
    $P -m "$M" stop || echo 'Owned shutdown incomplete; inspect before any retry.' >&2
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
screen -dmS "$screen_name" -t bear_right_leg
$P -m "$M" register-screen "$screen_name"
for w in bear_left_leg bear_right_arm bear_left_arm bear_head auxiliary sense; do screen -S "$screen_name" -X screen -t "$w"; done
# Diagnostic output only; no change to driver startup or readiness.
driver_log_dir=$(mktemp -d "$PWD/RL/logs/driver_startup_$(date +%Y%m%d_%H%M%S)_XXXXXX")
echo "Driver startup logs: $driver_log_dir"
printf '%s\n' "$driver_log_dir" > "$PWD/RL/logs/session/driver_log_dir.txt"
screen -S "$screen_name" -X logfile "$driver_log_dir/screen_%n.log"
screen -S "$screen_name" -X logfile flush 1
for role in bear_right_leg bear_left_leg bear_right_arm bear_left_arm bear_head sense; do
  screen -S "$screen_name" -p "$role" -X log on
done
read -r -p 'Feet off floor, rope carries weight. ENTER starts five BEAR drivers: ' _
for role in bear_right_leg bear_left_leg bear_right_arm bear_left_arm bear_head; do
  screen -S "$screen_name" -p "$role" -X stuff "$P -m $M run $role$(printf '\r')"
done
sleep 1
for pair in 'bear_right_leg rl' 'bear_left_leg ll' 'bear_right_arm ra' 'bear_left_arm la' 'bear_head h'; do
  read -r role selection <<< "$pair"; screen -S "$screen_name" -p "$role" -X stuff "$selection$(printf '\r')"
done
wait_threads() {
  for i in $(seq 1 100); do
    if "$P" -c 'import sys; from RL.shared_adapter import segment; s=segment("THREAD_STATE",writable=False); v=s.get(); s.close(); sys.exit(0 if all(v[k][0]==1 for k in sys.argv[1:]) else 1)' "$@" 2>/dev/null; then return 0; fi
    sleep .1
  done
  echo "Thread readiness failed: $*; do not reset memory or retry without vendor diagnosis." >&2
  {
    date -Is
    "$P" -c 'import sys; from RL.shared_adapter import segment; s=segment("THREAD_STATE",writable=False); v=s.get(); s.close(); names=("bear_right_leg","bear_left_leg","bear_right_arm","bear_left_arm","bear_head","sense"); print("Thread state (expected 1 for awaited roles):"); [print(f"  {k}={v[k][0]:g}" + (" [awaited]" if k in sys.argv[1:] else "")) for k in names]' "$@" || true
  } 2>&1 | tee "$driver_log_dir/timeout_state.txt" || true
  for role in bear_right_leg bear_left_leg bear_right_arm bear_left_arm bear_head sense; do
    screen -S "$screen_name" -p "$role" -X hardcopy -h "$driver_log_dir/$role.txt" || true
  done
  echo "Driver startup logs: $driver_log_dir" >&2
  return 1
}
wait_threads bear_right_leg bear_left_leg bear_right_arm bear_left_arm bear_head
read -r -p 'Feet off floor, rope carries weight. ENTER runs vendor body initialization; limbs WILL MOVE: ' _
screen -S "$screen_name" -p auxiliary -X stuff "$P -m $M run initialize_no_fingers$(printf '\r')"
$P -m "$M" wait-init initialize_no_fingers
read -r -p 'Feet remain off floor and rope carries weight. ENTER starts sense: ' _
screen -S "$screen_name" -p sense -X stuff "$P -m $M run sense$(printf '\r')"
wait_threads sense
echo 'Controller starts read only. Feet flat, rope slack: follow the ENTER prompts.'
controller_failed=0
if "$P" -m "$M" run controller --profile test --control gamepad; then
  echo 'Exit acknowledged in controller; stopping registered drivers.'
else
  controller_failed=1
  echo 'Controller stopped or faulted. Rope must hold the robot; PRESS PHYSICAL E-STOP.' >&2
  while true; do read -r -p 'Lift feet clear, press physical E-STOP; type e and ENTER to stop this session: ' answer </dev/tty; [ "$answer" = e ] && break; done
fi
$P -m "$M" stop
trap - EXIT INT TERM
echo 'Owned shutdown completed; verify physical support and motor state.'
if [ "$controller_failed" -ne 0 ]; then exit 3; fi
