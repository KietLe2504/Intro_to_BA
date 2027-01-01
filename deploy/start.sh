#!/usr/bin/env bash
set -eu
export PORT=${PORT:-7860}
ui() { exec streamlit run ui/streamlit_app.py --server.port "$1" --server.address "$2" --server.headless true; }
case "${APP_MODE:-all}" in
  api) exec uvicorn app.main:app --host 0.0.0.0 --port "$PORT" ;;
  ui) ui "$PORT" 0.0.0.0 ;;
  all)
    export API_URL=http://127.0.0.1:8000
    trap 'kill $(jobs -pr) 2>/dev/null || true' EXIT
    trap 'exit 0' INT TERM
    uvicorn app.main:app --host 127.0.0.1 --port 8000 &
    ui 8501 127.0.0.1 &
    caddy run --config Caddyfile --adapter caddyfile &
    wait -n
    exit 1 ;;
  *) echo 'Expected APP_MODE=all, ui or api' >&2; exit 2 ;;
esac
