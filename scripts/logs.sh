#!/usr/bin/env bash
# View the request/health logs written by the logging proxy.
#   bash scripts/logs.sh                    follow today's log live (Ctrl+C to stop)
#   bash scripts/logs.sh errors             today's failed requests (lines marked FAIL)
#   bash scripts/logs.sh health             today's health-check lines
#   bash scripts/logs.sh day 2026-12-07     show one day's log (scroll with arrows, q to quit)
#   bash scripts/logs.sh search "invoice"   search every day's log for some text (case-insensitive)
#   bash scripts/logs.sh csv                merge all daily CSVs into logs/all.csv (for Excel / sorting)
set -euo pipefail
source "$(dirname "$0")/common.sh"

TODAY="$LOG_DIR/$(date +%F).log"
LINE='^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]{8}  '     # every log line starts with "YYYY-MM-DD HH:MM:SS  "

case "${1:-follow}" in
    follow)
        [ -e "$LOG_DIR/latest.log" ] || die "No log yet in $LOG_DIR. Is the proxy running? (systemctl status llama-proxy)"
        tail -n 30 -F "$LOG_DIR/latest.log" ;;
    errors)
        [ -f "$TODAY" ] || die "No log for today yet."
        grep -E "${LINE}FAIL " "$TODAY" || echo "No errors today." ;;
    health)
        [ -f "$TODAY" ] || die "No log for today yet."
        grep -E "${LINE}[A-Z]+ +HEALTH " "$TODAY" || echo "No health lines today yet." ;;
    day)
        f="$LOG_DIR/${2:?give a date, e.g. 2026-12-07}.log"
        [ -f "$f" ] || die "No log for $2. Available: $(ls "$LOG_DIR" | grep -E '^[0-9-]+\.log$' | tr '\n' ' ')"
        less "$f" ;;
    search)
        grep -h -i -- "${2:?give text to search for}" "$LOG_DIR"/????-??-??.log || echo "No matches." ;;
    csv)
        out="$LOG_DIR/all.csv"
        awk 'FNR > 1 || NR == 1' "$LOG_DIR"/????-??-??.csv > "$out"
        echo "Wrote $out ($(($(wc -l < "$out") - 1)) rows)" ;;
    *)
        sed -n '2,8p' "$0" ;;
esac
