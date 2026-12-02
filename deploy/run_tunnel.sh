#!/usr/bin/env bash
# Serve the visualisation from this machine on a temporary public HTTPS URL.
#
#   ./deploy/run_tunnel.sh
#
# Needs the viz extra (`pip install -e ".[viz]"`) and cloudflared
# (`brew install cloudflared`). Ctrl-C stops both processes; the URL changes on every start.
# For a URL that survives this machine, deploy the Dockerfile to a host instead (see README).

set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${PORT:-7860}"

command -v solara >/dev/null || { echo "solara not found: pip install -e '.[viz]'" >&2; exit 1; }
command -v cloudflared >/dev/null || { echo "cloudflared not found: brew install cloudflared" >&2; exit 1; }

solara run src/wildlife/viz/web.py --host 0.0.0.0 --port "$PORT" --no-open --production &
SOLARA_PID=$!
trap 'kill "$SOLARA_PID" 2>/dev/null || true' EXIT INT TERM

echo "app on http://localhost:$PORT, opening a public tunnel ..."
cloudflared tunnel --url "http://localhost:$PORT" --no-autoupdate
