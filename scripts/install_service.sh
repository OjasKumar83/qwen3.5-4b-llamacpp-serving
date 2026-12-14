#!/usr/bin/env bash
# Installs three systemd services so the model is always available:
#   llama-server  the model server         (localhost:$LLAMA_PORT, internal)
#   llama-proxy   the logging proxy         (http://$HOST:$PORT, OpenAI-compatible; writes logs/)
#   llama-api     the REST API for clients  (http://$API_HOST:$API_PORT/chat, FastAPI)
# All start at boot, restart if they crash and keep running after you log out.
# After changing config.env just run:  sudo systemctl restart llama-server llama-proxy llama-api
set -euo pipefail
source "$(dirname "$0")/common.sh"

[ -x "$ROOT/.venv/bin/python" ] || die "Python venv missing. Run: bash scripts/01_install_deps.sh"

# write_unit <name> <description> <after/wants> <start script> <restart policy>
write_unit() {
    info "Writing /etc/systemd/system/$1.service (runs as $USER from $ROOT)"
    sudo tee "/etc/systemd/system/$1.service" >/dev/null <<UNIT
[Unit]
Description=$2
After=network-online.target $3
Wants=network-online.target $3

[Service]
Type=simple
User=$USER
WorkingDirectory=$ROOT
ExecStart=/usr/bin/env bash $ROOT/scripts/$4
Restart=$5
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
}

write_unit llama-server "llama.cpp server ($MODEL_FILE)"                        ""                    start_server.sh on-failure
write_unit llama-proxy  "Logging proxy in front of llama-server"                 llama-server.service  start_proxy.sh  always
write_unit llama-api    "REST API for clients (FastAPI) in front of the proxy"   llama-proxy.service   start_api.sh    always

sudo systemctl daemon-reload
sudo systemctl enable llama-server llama-proxy llama-api
sudo systemctl restart llama-server llama-proxy llama-api

info "Waiting for the model to load"
for i in $(seq 1 90); do
    if curl -s "http://127.0.0.1:$API_PORT/health" | grep -q ok; then
        echo "REST API for clients:       http://<server-ip>:$API_PORT/chat   (docs: http://<server-ip>:$API_PORT/docs)"
        echo "OpenAI-compatible for apps: http://$HOST:$PORT/v1   (model name: $MODEL_ALIAS)"
        break
    fi
    [ "$i" = 90 ] && echo "Not up after 90 s. Check: journalctl -u llama-server -n 50   and   journalctl -u llama-api -n 50"
    sleep 1
done
systemctl --no-pager --lines=0 status llama-server llama-proxy llama-api | grep -E '●|Active:'
echo -e "
Live request log:  bash scripts/logs.sh
Service logs:      journalctl -u llama-server -f   journalctl -u llama-proxy -f   journalctl -u llama-api -f
Restart:           sudo systemctl restart llama-server llama-proxy llama-api
Stop:              sudo systemctl stop llama-api llama-proxy llama-server"
