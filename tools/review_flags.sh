#!/bin/sh
# Scheduled entry point for tools/review_flags.py (see tools/local.vocab-drill.flags.plist).
# Logs to ~/Library/Logs/vocab-drill-flags.log; a macOS notification when words change or a run fails.
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
lock=/tmp/vocab-drill-flags.lock
mkdir "$lock" 2>/dev/null || { echo "$(date): already running"; exit 0; }
trap 'rmdir "$lock"' EXIT
echo "== $(date)"
out=$(.venv/bin/python tools/review_flags.py 2>&1); status=$?
echo "$out"
notify() { /usr/bin/osascript -e "display notification \"$1\" with title \"vocab-drill flags\"" >/dev/null 2>&1; }
if [ $status -ne 0 ]; then notify "Failed: $(echo "$out" | tail -1 | tr -d '"')"
elif echo "$out" | grep -q '^.* pushed '; then notify "$(echo "$out" | grep -c '^[0-9:]*   [^ ]') word(s) re-chosen and deployed"
fi
exit $status
