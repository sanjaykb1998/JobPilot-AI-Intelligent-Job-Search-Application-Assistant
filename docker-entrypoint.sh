#!/bin/sh
set -eu

service="${SERVICE:-backend}"
port="${PORT:-8000}"

if [ "${RUN_DB_INIT:-false}" = "true" ]; then
  python -m jobpilot.init_db
fi

case "$service" in
  backend)
    exec python -m uvicorn jobpilot.main:app \
      --host 0.0.0.0 \
      --port "$port" \
      --workers 1
    ;;
  streamlit)
    exec python -m streamlit run streamlit_app.py \
      --server.address 0.0.0.0 \
      --server.port "$port" \
      --server.headless true \
      --browser.gatherUsageStats false
    ;;
  *)
    echo "Unsupported SERVICE '$service'. Use 'backend' or 'streamlit'." >&2
    exit 2
    ;;
esac
