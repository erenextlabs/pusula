#!/usr/bin/env bash
# Keeps a long LLM stage moving on a shared (time-sliced) GPU.
#
# On shared GPUs a long-lived process can lose the device to another tenant and stay blocked for a
# long time, while a fresh process gets it back within seconds. This watchdog watches the stage's
# output files; when they stop growing for STALL seconds it restarts the server and the stage
# (both resumable), then gives them GRACE seconds to start before checking again. It stops only what it started: its
# tmux sessions are named after the done marker, so several watchdogs and other jobs can share the machine.
#
#   bash scripts/gpu_watchdog.sh <done-marker> <server-cmd> <stage-cmd> <output-file>...
#   (pass "" as <server-cmd> for stages that need no server, e.g. d3 labeling or training)
#
# Environment: STALL (default 240), GRACE (default 300), CHECK (default 20), MAX_RESTARTS (default 12).
#              FAST (default 120), MAX_FAST (default 2 consecutive fast crashes).
#              ALIVE_FILE (optional progress by mtime), STAGE_LOG (optional log to tail on failure).
set -uo pipefail

DONE=$1; SERVER_CMD=$2; STAGE_CMD=$3; shift 3
OUTPUTS=("$@")
STALL=${STALL:-240}; GRACE=${GRACE:-300}; CHECK=${CHECK:-20}; MAX_RESTARTS=${MAX_RESTARTS:-12}
FAST=${FAST:-120}; MAX_FAST=${MAX_FAST:-2}; ALIVE_FILE=${ALIVE_FILE:-}; STAGE_LOG=${STAGE_LOG:-}

log() { echo "[$(date -u +%F' '%T)] $*"; }
lines() { cat "${OUTPUTS[@]}" 2>/dev/null | wc -l; }
mtime() {
  if [[ -n $ALIVE_FILE && -f $ALIVE_FILE ]]; then
    stat -c '%y' -- "$ALIVE_FILE" 2>/dev/null || stat -f '%m' -- "$ALIVE_FILE" 2>/dev/null
  fi
}

id=$(printf '%s' "$DONE" | cksum | cut -d' ' -f1)
STAGE="stage-$id"; SERVER="server-$id"

# Ends every program of the two sessions, also one that is blocked on the GPU and ignores its closed terminal.
stop_sessions() {
  local sids sid
  sids=$(for s in "$STAGE" "$SERVER"; do tmux list-panes -s -t "=$s" -F '#{pane_pid}' 2>/dev/null; done)
  for sid in $sids; do pkill -TERM -s "$sid" 2>/dev/null; done
  [[ -z $sids ]] || sleep 5
  for sid in $sids; do pkill -KILL -s "$sid" 2>/dev/null; done
  tmux kill-session -t "=$STAGE" 2>/dev/null
  tmux kill-session -t "=$SERVER" 2>/dev/null
}

fail() {
  log "$1"
  if [[ -n $STAGE_LOG && -f $STAGE_LOG ]]; then tail -n 20 -- "$STAGE_LOG"; fi
  stop_sessions
  exit 1
}

restart() {
  log "restart: $1"
  stop_sessions
  sleep 2
  [[ -n $SERVER_CMD ]] && tmux new-session -d -s "$SERVER" "$SERVER_CMD"
  started=$(date +%s)
  tmux new-session -d -s "$STAGE" "$STAGE_CMD"
}

restarts=0; fast_crashes=0
if [[ ! -f $DONE ]]; then
  if tmux has-session -t "=$STAGE" 2>/dev/null; then
    started=$(tmux display-message -p -t "=$STAGE:" '#{session_created}' 2>/dev/null)
    [[ $started =~ ^[0-9]+$ ]] || started=$(date +%s)
  elif [[ ! -f $DONE ]]; then
    restart "start"
  fi
fi
last=$(lines); last_mtime=$(mtime); since=$(( $(date +%s) + GRACE ))
while [[ ! -f $DONE ]]; do
  sleep "$CHECK"
  [[ ! -f $DONE ]] || break
  now=$(date +%s)
  if ! tmux has-session -t "=$STAGE" 2>/dev/null; then
    [[ ! -f $DONE ]] || break
    reason="stage exited without done marker after $((now - started))s"
    # The stage may have exited at any point since the last poll.
    if (( now - started - CHECK < FAST )); then
      fast_crashes=$((fast_crashes + 1))
      if (( fast_crashes >= MAX_FAST )); then
        fail "giving up after $fast_crashes consecutive fast crashes: $reason"
      fi
    else
      fast_crashes=0
    fi
  else
    cur=$(lines); cur_mtime=$(mtime)
    if [[ $cur != "$last" || ( -n $cur_mtime && $cur_mtime != "$last_mtime" ) ]]; then
      last=$cur; last_mtime=$cur_mtime; since=$now
      continue
    fi
    (( now - since > STALL )) || continue
    fast_crashes=0
    reason="no progress for $((now - since))s at $cur lines"
  fi
  [[ ! -f $DONE ]] || break
  if (( restarts >= MAX_RESTARTS )); then
    fail "giving up after $MAX_RESTARTS restarts: $reason"
  fi
  restarts=$((restarts + 1))
  restart "$reason (restart #$restarts)"
  last=$(lines); last_mtime=$(mtime); since=$(( $(date +%s) + GRACE ))
done
log "done marker found: $DONE ($restarts restarts)"
