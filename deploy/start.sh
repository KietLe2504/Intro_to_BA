#!/bin/sh
# APP_MODE: all (default: Streamlit public on $PORT, API internal on 8000) | api | ui
PORT="${PORT:-7860}"
export SCORE_LOG="${SCORE_LOG:-/tmp/scores.jsonl}"
case "${APP_MODE:-all}" in
  api) exec uvicorn app.main:app --host 0.0.0.0 --port "$PORT" ;;
  ui)  exec streamlit run ui/streamlit_app.py --server.port "$PORT" --server.address 0.0.0.0 --server.headless true ;;
  *)   uvicorn app.main:app --host 127.0.0.1 --port 8000 &
       export API_URL="http://127.0.0.1:8000"
       exec streamlit run ui/streamlit_app.py --server.port "$PORT" --server.address 0.0.0.0 --server.headless true ;;
esac
