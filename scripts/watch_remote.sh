#!/usr/bin/env bash
# Watch a long job in the Kaggle session (via scripts/kjupyter.py) until its process exits.
#   bash scripts/watch_remote.sh <pgrep pattern> <remote log> [grep -E filter] [interval s] [max checks]
# Prints the filtered log tail whenever it changes; ends with "FINISHED" when the process is gone.
set -u
cd "$(dirname "$0")/.." || exit 1
export MSYS_NO_PATHCONV=1
PAT="$1"; LOG="$2"; FILTER="${3:-.}"; INTERVAL="${4:-180}"; MAX="${5:-80}"
PY=.venv/Scripts/python; [ -x "$PY" ] || PY=python
prev=""
for _ in $(seq 1 "$MAX"); do
  out=$("$PY" scripts/kjupyter.py sh "grep -E '$FILTER' '$LOG' | tail -40; pgrep -f '$PAT' | grep -vx \$\$ | grep -q . && echo __RUNNING__ || echo __DONE__" --timeout 90 2>&1)
  # (the remote shell running this check has PAT in its own command line: exclude its pid, \$\$)
  body=$(grep -v "^__" <<<"$out")
  if [ "$body" != "$prev" ]; then printf '[%s]\n%s\n' "$(date +%H:%M)" "$body"; prev="$body"; fi
  if grep -q "^__DONE__" <<<"$out"; then echo "FINISHED"; exit 0; fi
  grep -q "^__RUNNING__" <<<"$out" || echo "[$(date +%H:%M)] session unreachable"
  sleep "$INTERVAL"
done
echo "watch timeout"
exit 1
